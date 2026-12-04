"""Generate P/S first-arrival labels from a Cartesian 3-D velocity grid."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

AXIS_KEYS = ("x_km", "y_km", "z_km")
CSV_HEADER = ("x_km", "y_km", "depth_km", "vp_km_s", "vs_km_s")


def read_grid(path):
    embedded = None
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig") as stream:
            if tuple(field.strip() for field in stream.readline().split(",")) != CSV_HEADER:
                raise ValueError(f"velocity CSV requires these columns in order: {', '.join(CSV_HEADER)}")
            table = np.loadtxt(stream, delimiter=",", ndmin=2)
        if table.shape[1] != 5 or not np.isfinite(table).all():
            raise ValueError("velocity CSV requires five finite numeric columns")
        axes = tuple(np.unique(column) for column in table[:, :3].T)
        shape = tuple(len(axis) for axis in axes[::-1])
        indices = tuple(np.searchsorted(axis, coord) for axis, coord in zip(axes, table[:, :3].T))
        if len(table) != math.prod(shape) or len(np.unique(np.ravel_multi_index(indices[::-1], shape))) != len(table):
            raise ValueError("velocity CSV must contain each Cartesian grid node exactly once")
        speeds = np.empty((2, *shape), dtype=np.float64)
        speeds[(slice(None), *indices[::-1])] = table[:, 3:].T
    else:
        with np.load(path, allow_pickle=False) as data:
            axes = tuple(np.asarray(data[key], dtype=np.float64) for key in AXIS_KEYS)
            speeds = np.stack([np.asarray(data[key], dtype=np.float64) for key in ("vp", "vs")])
            if "geometry_json" in data:
                embedded = json.loads(str(data["geometry_json"].item()))
    spacing = []
    for name, axis in zip(AXIS_KEYS, axes):
        if axis.ndim != 1 or axis.size < 3 or not np.isfinite(axis).all():
            raise ValueError(f"{name} must contain at least three finite coordinates")
        steps = np.diff(axis)
        if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-5, atol=1e-8):
            raise ValueError(f"{name} must be increasing and evenly spaced")
        spacing.append(float(steps[0]))
    shape = tuple(len(axis) for axis in axes[::-1])
    if speeds.shape != (2, *shape) or not np.isfinite(speeds).all():
        raise ValueError(f"vp and vs must be finite arrays of shape (Nz, Ny, Nx) = {shape}")
    if np.any(speeds[1] <= 0) or np.any(speeds[0] <= speeds[1]):
        raise ValueError("each grid cell must have vp > vs > 0 in km/s")
    return axes, speeds, tuple(spacing[::-1]), embedded


def normalize_geometry(geometry, axes):
    projection = geometry["projection"]
    if projection == "AEQD":
        projection = {"type": "aeqd", "units": "km", "lon0": geometry["lon0"], "lat0": geometry["lat0"]}
    if not isinstance(projection, dict) or projection.get("units") not in ("km", "m"):
        raise ValueError("grid geometry requires an AEQD or PROJ projection in km or m")
    if projection.get("type") == "aeqd":
        lon0, lat0 = float(projection["lon0"]), float(projection["lat0"])
        if not (-180 <= lon0 <= 180 and -90 <= lat0 <= 90):
            raise ValueError("invalid AEQD center")
        projection = {**projection, "lon0": lon0, "lat0": lat0}
        if "radius_km" in projection:
            radius = float(projection["radius_km"])
            if not (0 < radius < math.inf):
                raise ValueError("AEQD sphere radius must be positive and finite")
            projection["radius_km"] = radius
    elif projection.get("type") != "proj" or not isinstance(projection.get("crs"), str) or not projection["crs"]:
        raise ValueError("grid geometry requires AEQD or a nonempty projected PROJ CRS")

    grid_bounds = [[float(axis[0]), float(axis[-1])] for axis in axes]
    source_default = grid_bounds[:2] + [[max(0, grid_bounds[2][0]), grid_bounds[2][1]]]
    receiver_default = grid_bounds[:2] + [[0, 0]]
    geometry = {
        "projection": projection,
        "source_bounds_km": geometry.get("source_bounds_km", source_default),
        "receiver_bounds_km": geometry.get("receiver_bounds_km", receiver_default),
        "vertical_datum": geometry.get("vertical_datum", "mean_sea_level"),
    }
    indexes = []
    for name in ("source_bounds_km", "receiver_bounds_km"):
        bounds = np.asarray(geometry[name], dtype=np.float64)
        if bounds.shape != (3, 2) or not np.isfinite(bounds).all():
            raise ValueError(f"{name} must contain three finite [min,max] pairs in XYZ order")
        choices = []
        for axis, (lo, hi) in zip(axes, bounds):
            nodes = np.flatnonzero((axis >= lo) & (axis <= hi))
            if lo < axis[0] or hi > axis[-1] or not len(nodes):
                raise ValueError(f"{name} must fit inside the grid and include nodes on every axis")
            choices.append(nodes)
        if name == "source_bounds_km" and (bounds[2, 0] < 0 or any(len(nodes) < 2 for nodes in choices)):
            raise ValueError("source search needs nonnegative depths and at least two nodes along each axis")
        # Publish the extent of the nodes that actually participate in sampling.
        geometry[name] = [[float(axis[nodes[0]]), float(axis[nodes[-1]])] for axis, nodes in zip(axes, choices)]
        indexes.append(choices)
    return geometry, *indexes


def decode(flat, choices):
    return np.stack([nodes[i] for nodes, i in zip(choices, np.unravel_index(flat, tuple(map(len, choices))))], axis=-1)


def sample_labels(axes, speeds, spacing, source_nodes, receiver_choices, count, rng):
    import skfmm

    receiver_count = math.prod(map(len, receiver_choices))
    source, station, times = [], [], []
    for index, node in enumerate(source_nodes, 1):
        positions = [int(np.searchsorted(choices, value)) for choices, value in zip(receiver_choices, node)]
        shared = all(pos < len(choices) and choices[pos] == value
                     for choices, value, pos in zip(receiver_choices, node, positions))
        if count > receiver_count - shared:
            raise ValueError("not enough distinct, noncoincident receiver nodes")
        selected = rng.choice(receiver_count - shared, count, replace=False)
        if shared:
            excluded = np.ravel_multi_index(positions, tuple(map(len, receiver_choices)))
            selected += selected >= excluded
        receivers = decode(selected, receiver_choices)
        phi = np.ones(speeds.shape[1:], dtype=np.float64)
        phi[tuple(node[::-1])] = 0
        receiver_zyx = tuple(receivers[:, ::-1].T)
        arrivals = [skfmm.travel_time(phi, speed, dx=spacing)[receiver_zyx] for speed in speeds]
        if any(np.ma.is_masked(arrival) for arrival in arrivals):
            raise ValueError("FMM could not reach a receiver on the provided grid")
        arrivals = np.stack(arrivals, axis=-1)
        if not np.isfinite(arrivals).all() or np.any(arrivals <= 0):
            raise ValueError("FMM returned invalid times for distinct source/receiver nodes")
        source.append(np.broadcast_to([axis[i] for axis, i in zip(axes, node)], (count, 3)))
        station.append(np.stack([axis[i] for axis, i in zip(axes, receivers.T)], axis=-1))
        times.append(arrivals)
        if index % max(1, len(source_nodes) // 5) == 0 or index == len(source_nodes):
            print(f"FMM {index}/{len(source_nodes)} sources", flush=True)
    return dict(zip(("source", "station", "times"),
                    (np.concatenate(records).astype("f") for records in (source, station, times))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path, help="velocity NPZ or regular Cartesian grid CSV")
    parser.add_argument("output", type=Path, help="output training and validation NPZ")
    parser.add_argument("--geometry", type=Path, help="projection and bounds JSON (optional if embedded in the grid NPZ)")
    parser.add_argument("--name", help="model name, defaults to the velocity grid filename stem")
    parser.add_argument("--train-sources", type=int, default=256)
    parser.add_argument("--validation-sources", type=int, default=64)
    parser.add_argument("--receivers-per-source", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2913)
    args = parser.parse_args()
    if args.output.suffix != ".npz" or min(args.train_sources, args.validation_sources, args.receivers_per_source) < 1:
        parser.error("output must end in .npz and sample counts must be positive")
    if args.output.resolve() == args.grid.resolve():
        parser.error("write the samples to a different file than the velocity grid")
    axes, speeds, spacing, embedded = read_grid(args.grid)
    if not args.geometry and embedded is None:
        parser.error("supply --geometry for a velocity grid without embedded geometry_json")
    raw = json.loads(args.geometry.read_text(encoding="utf-8")) if args.geometry else embedded
    geometry, source_choices, receiver_choices = normalize_geometry(raw, axes)
    if embedded is not None and args.geometry:
        original, *_ = normalize_geometry(embedded, axes)
        grid_projection, output_projection = (
            {k: v for k, v in item["projection"].items() if k != "units"}
            for item in (original, geometry)
        )
        if grid_projection != output_projection or original["vertical_datum"] != geometry["vertical_datum"]:
            raise ValueError("supplied geometry changes the grid's projection or vertical datum")
    rng = np.random.default_rng(args.seed)
    available = math.prod(map(len, source_choices))
    wanted = args.train_sources + args.validation_sources
    if wanted > available:
        parser.error(f"requested {wanted} different source nodes, but only {available} are in the domain")
    nodes = decode(rng.choice(available, wanted, replace=False), source_choices)
    digest = sha256()
    with args.grid.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = {"name": args.name or args.grid.stem, "geometry": geometry, "solver": "scikit-fmm",
                "velocity_grid_sha256": digest.hexdigest(), "spacing_zyx_km": list(spacing), "seed": args.seed,
                "training_sources": args.train_sources, "validation_sources": args.validation_sources}
    arrays = {"metadata_json": json.dumps(metadata, allow_nan=False),
              "slowness": 1 / speeds.mean(axis=(1, 2, 3)).astype("f")}
    for prefix, split in (("train", nodes[:args.train_sources]), ("validation", nodes[args.train_sources:])):
        arrays.update({f"{prefix}_{key}": value for key, value in
                       sample_labels(axes, speeds, spacing, split, receiver_choices, args.receivers_per_source, rng).items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
