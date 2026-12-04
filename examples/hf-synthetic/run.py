"""Run a single C++ batch using the published noisy synthetic location test."""
import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

REVISION = "6c31829582fe7db45beab0aa56c5a1d8afa3e0e7"
SOURCE_FILE = "data/synthetic/loc.synth_arrivals_skfmm_noise.new.txt"
SOURCE_SHA256 = "ba6bc0f4aa92e2e03e26eacaa3db1b27ec083d42456bf14cb43f70f46adc7a81"
SOURCE_URL = f"https://huggingface.co/cangyeone/robust_bayes_location/resolve/{REVISION}/{SOURCE_FILE}"
UTC_BASE = datetime(2022, 9, 5, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[2]


@dataclass
class Event:
    id: int
    longitude: float
    latitude: float
    depth_km: float
    origin: Decimal
    stations: dict = field(default_factory=dict)
    picks: list = field(default_factory=list)

    def truth(self):
        return {"longitude": self.longitude, "latitude": self.latitude, "depth_km": self.depth_km,
                "origin_time": UTC_BASE.timestamp() + float(self.origin)}


def read_events(source):
    data = source.read_bytes()
    if sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"source differs from the pinned public test file: {SOURCE_URL}")
    events = []
    for line in data.decode("utf-8").splitlines():
        values = line.split()
        if not values:
            continue
        if values[0].isdigit():
            event = Event(int(values[0]), float(values[8]), float(values[7]), float(values[9]), Decimal(values[5]))
            events.append(event)
            continue
        network, station, phase = values[:3]
        station_id = f"{network}.{station}"
        longitude, latitude = map(float, values[-2:])
        position = {"id": station_id, "longitude": longitude, "latitude": latitude}
        if event.stations.setdefault(station_id, position) != position:
            raise ValueError(f"inconsistent coordinates for event {event.id} station {station_id}")
        arrival = Decimal(values[3])
        if abs(arrival - event.origin - Decimal(values[4])) > Decimal("0.0001"):
            raise ValueError(f"inconsistent arrival columns for event {event.id}")
        # Change only the time encoding; keep the published noisy arrival.
        if phase == "P":
            absolute = UTC_BASE.timestamp() + float(arrival)
        else:
            offset = timedelta(microseconds=int(arrival * 1_000_000))
            absolute = (UTC_BASE + offset).isoformat(timespec="microseconds").replace("+00:00", "Z")
        event.picks.append({"station_id": station_id, "phase": phase, "time": absolute})
    return events


def select(events, count):
    eligible = [ev for ev in events if len({(x["longitude"], x["latitude"])
                                           for x in ev.stations.values()}) >= 4]
    if not 1 <= count <= min(1000, len(eligible)):
        raise ValueError("event count must be within [1, 1000]")
    return [eligible[(2 * i + 1) * len(eligible) // (2 * count)] for i in range(count)]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as output:
        for row in records:
            output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def write_inputs(stations_path, events_path, events):
    catalog = {}
    for event in events:
        for station_id, station in event.stations.items():
            if catalog.setdefault(station_id, station) != station:
                raise ValueError(f"inconsistent catalog coordinates for station {station_id}")
    write_jsonl(stations_path, catalog.values())
    write_jsonl(events_path, ({"id": event.id, "picks": event.picks} for event in events))
    return len(catalog)


def horizontal_km(a, b):
    lat_a, lat_b = map(math.radians, (a["latitude"], b["latitude"]))
    lon_diff = math.radians(a["longitude"] - b["longitude"])
    hav = math.sin((lat_a - lat_b) / 2)**2 + math.cos(lat_a) * math.cos(lat_b) * math.sin(lon_diff / 2)**2
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, hav)))


def compare(events, actual, elapsed):
    metadata = actual[0]["metadata"]
    windows = {row["metadata"]["inference"]["window"]: row["metadata"]["inference"] for row in actual}
    inference = {key: sum(window[key] for window in windows.values())
                 for key in ("runs", "mixed_event_runs", "z_refit_runs", "diagnostic_runs")}
    inference.update({"max_rows": max(window["max_rows"] for window in windows.values()),
                      "event_windows": len(windows),
                      "max_active_events": max(window["active_events"] for window in windows.values())})
    if [row["id"] for row in actual] != [event.id for event in events]:
        raise ValueError("response event IDs or order do not match the request")
    errors, rows = [], []
    for event, result in zip(events, actual):
        row = {"id": event.id, "station_count": len(event.stations), "pick_count": len(event.picks),
               "truth": event.truth()}
        if "error" in result:
            row["error"] = result["error"]
        else:
            truth, located = row["truth"], result["event"]
            deviations = {"horizontal_km": horizontal_km(located, truth),
                          "depth_km": abs(located["depth_km"] - truth["depth_km"]),
                          "origin_s": abs(located["origin_time"] - truth["origin_time"])}
            errors.append(deviations)
            row.update({"located": located, "absolute_error": deviations, "rms_s": result["rms_s"],
                        "used_picks": result["used_picks"], "used_station_count": result["used_station_count"],
                        "z_excluded_picks": result["z_excluded_picks"],
                        "has_error_ellipsoid": result["error_ellipsoid"] is not None,
                        "excluded_picks": result["total_picks"] - result["used_picks"]})
        rows.append(row)
    aggregate = {f"median_{key}": statistics.median(error[key] for error in errors)
                 for key in ("horizontal_km", "depth_km", "origin_s")} if errors else {}
    measured = [row for row in rows if "located" in row]
    return {"source": {"url": SOURCE_URL, "revision": REVISION, "sha256": SOURCE_SHA256,
                       "utc_baseline": UTC_BASE.isoformat()},
            "model": metadata["model"], "device": metadata["device"],
            "requested_events": len(events), "located_events": len(errors),
            "failed_events": len(events) - len(errors), "input_picks": sum(len(e.picks) for e in events),
            "z_excluded_picks": sum(row["z_excluded_picks"] for row in measured),
            "ellipsoid_events": sum(row["has_error_ellipsoid"] for row in measured),
            "median_used_stations": statistics.median(row["used_station_count"] for row in measured) if measured else None,
            "inference": inference, "elapsed_s": round(elapsed, 3),
            "errors_over_located_events": aggregate, "events": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned noisy synthetic text file")
    parser.add_argument("--out-dir", type=Path, default=REPO / ".cache/hf-synthetic")
    parser.add_argument("--locator", type=Path, default=REPO / "build/seismicx-locate")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    events = select(read_events(args.source), args.count)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stations = args.out_dir / "stations.jsonl"
    picks = args.out_dir / "events.jsonl"
    output = args.out_dir / "result.jsonl"
    count = write_inputs(stations, picks, events)
    print(f"Prepared {len(events)} events and {count} unique stations in {args.out_dir}", flush=True)
    command = [str(args.locator.resolve()), "--model-config", str(REPO / "models/time.v1.0.model.json"),
               "--locator-config", str(Path(__file__).with_name("locator-options.json")),
               "--device", args.device, "--stations", str(stations), "--events", str(picks)]
    start = time.perf_counter()
    with output.open("w", encoding="utf-8") as stream, (args.out_dir / "locator.log").open("w") as log:
        subprocess.run(command, stdout=stream, stderr=log, check=True)
    elapsed = time.perf_counter() - start
    with output.open(encoding="utf-8") as stream:
        result = compare(events, [json.loads(line) for line in stream], elapsed)
    result["unique_input_stations"] = count
    result["inputs_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest() for path in (stations, picks)}
    report = args.out_dir / "comparison.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"events", "source"}}, indent=2))


if __name__ == "__main__":
    main()
