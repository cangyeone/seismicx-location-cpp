"""Compare C++ JSONL and bayesloc catalog CSV against the pinned synthetic truth."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

from run import REVISION, SOURCE_SHA256, SOURCE_URL, UTC_BASE, horizontal_km, read_events, write_jsonl


ERROR_THRESHOLDS = {"horizontal_km": 50.0, "depth_km": 20.0, "origin_s": 5.0}


def index_rows(rows, id_field, label):
    indexed = {}
    for row in rows:
        event_id = int(row[id_field])
        if event_id in indexed:
            raise ValueError(f"{label}: duplicate event {event_id}")
        indexed[event_id] = row
    return indexed


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unix_seconds(value):
    if isinstance(value, str):
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            raise ValueError(f"arrival or origin time requires a UTC offset: {value}")
        return stamp.timestamp()
    return float(value)


def location(row):
    estimate = {key: float(row[key]) for key in ("longitude", "latitude", "depth_km")}
    estimate["origin_time"] = unix_seconds(row["origin_time"])
    if not all(math.isfinite(value) for value in estimate.values()):
        raise ValueError("location estimates must be finite")
    return estimate


def errors(estimate, truth):
    return {
        "horizontal_km": horizontal_km(estimate, truth),
        "depth_km": estimate["depth_km"] - truth["depth_km"],
        "origin_s": estimate["origin_time"] - truth["origin_time"],
    }


def validate_observations(event, request, cpp_row, python_row):
    if request["picks"] != event.picks:
        raise ValueError(f"event {event.id}: input picks differ from the archive")
    if len(event.picks) != cpp_row["total_picks"] or len(event.picks) != int(python_row["n_phases"]):
        raise ValueError(f"event {event.id}: input pick counts differ")
    arrivals = {(a["station_id"], a["requested_phase"]): a for a in cpp_row["arrivals"]}
    if len(arrivals) != len(event.picks):
        raise ValueError(f"event {event.id}: additional or missing C++ arrivals")
    for pick in event.picks:
        arrival = arrivals[pick["station_id"], pick["phase"]]
        observed = cpp_row["event"]["origin_time"] + arrival["observed_travel_time_s"]
        if abs(observed - unix_seconds(pick["time"])) > 1e-6:
            raise ValueError(f"event {event.id}: observed arrival time differs")


def statistics_for(values):
    absolute = [abs(value) for value in values]
    return {
        "median_absolute": statistics.median(absolute),
        "mae": statistics.mean(absolute),
        "p90_absolute": statistics.quantiles(absolute, n=10, method="inclusive")[-1],
        "rmse": math.sqrt(statistics.mean(value**2 for value in values)),
        "max_absolute": max(absolute),
    }


def aggregate(rows):
    metrics = {}
    for metric, threshold in ERROR_THRESHOLDS.items():
        cpp = [row["cpp"]["error"][metric] for row in rows]
        python = [row["python"]["error"][metric] for row in rows]
        cpp_metrics, python_metrics = statistics_for(cpp), statistics_for(python)
        if metric != "horizontal_km":
            cpp_metrics["mean_signed"] = statistics.mean(cpp)
            python_metrics["mean_signed"] = statistics.mean(python)
        cpp_closer = sum(abs(a) < abs(b) for a, b in zip(cpp, python))
        python_closer = sum(abs(b) < abs(a) for a, b in zip(cpp, python))
        metrics[metric] = {
            "cpp": cpp_metrics,
            "python": python_metrics,
            "paired_closer_count": {
                "cpp": cpp_closer,
                "python": python_closer,
                "tied": len(rows) - cpp_closer - python_closer,
            },
            "above_threshold_count": {
                "threshold": threshold,
                "cpp": sum(abs(value) > threshold for value in cpp),
                "python": sum(abs(value) > threshold for value in python),
            },
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="pinned noisy synthetic text file")
    parser.add_argument("--cpp", required=True, type=Path, help="C++ result JSONL")
    parser.add_argument("--python", required=True, type=Path, help="bayesloc catalog CSV")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    input_path = Path(__file__).with_name("events.jsonl")
    request = index_rows(load_jsonl(input_path), "id", "input")
    cpp = index_rows(load_jsonl(args.cpp), "id", "C++")
    with args.python.open(encoding="utf-8", newline="") as stream:
        python = index_rows(csv.DictReader(stream), "event_id", "Python")
    if len(request) != 100 or request.keys() != cpp.keys() or request.keys() != python.keys():
        raise ValueError("input and both outputs must contain the same 100 event IDs")
    truth = {event.id: event for event in read_events(args.source)}

    rows = []
    for event_id, input_row in request.items():
        event = truth[event_id]
        cpp_row, python_row = cpp[event_id], python[event_id]
        validate_observations(event, input_row, cpp_row, python_row)
        reference = event.truth()
        cpp_estimate = location(cpp_row["event"])
        python_estimate = location(python_row)
        rows.append({
            "id": event_id,
            "input_pick_count": len(event.picks),
            "truth": reference,
            "cpp": {"location": cpp_estimate, "error": errors(cpp_estimate, reference)},
            "python": {"location": python_estimate, "error": errors(python_estimate, reference)},
        })

    summary = {
        "source": {"url": SOURCE_URL, "revision": REVISION, "sha256": SOURCE_SHA256,
                   "utc_baseline": UTC_BASE.isoformat()},
        "sha256": {key: sha256(path.read_bytes()).hexdigest() for key, path in {
            "input_events_jsonl": input_path, "cpp_result_jsonl": args.cpp,
            "python_catalog_csv": args.python,
        }.items()},
        "event_count": len(rows),
        "input_pick_count": sum(row["input_pick_count"] for row in rows),
        "horizontal_distance": {"method": "spherical_great_circle", "earth_radius_km": 6371},
        "signed_error_convention": "estimate_minus_truth",
        "metrics": aggregate(rows),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "events.jsonl", rows)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
