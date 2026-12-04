"""Sample a layered velocity model using 3D geographic source/station pairs."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from taup_samples import create_model, sample, surface_velocity

MAX_DISTANCE = 350
MAX_DEPTH = 30
DISTANCE_STEP = 1
DEPTH_STEP = 0.25


def geographic_pairs(depths, distances, radius, rng):
    """Sample azimuth and source position; advance along a spherical geodesic."""
    shape = distances.shape
    lon = rng.uniform(-math.pi, math.pi, shape)
    lat = np.arcsin(rng.uniform(-0.95, 0.95, shape))
    azimuth = rng.uniform(-math.pi, math.pi, shape)
    angle = distances / radius
    station_lat = np.arcsin(np.sin(lat) * np.cos(angle) +
                            np.cos(lat) * np.sin(angle) * np.cos(azimuth))
    station_lon = lon + np.arctan2(np.sin(azimuth) * np.sin(angle) * np.cos(lat),
                                  np.cos(angle) - np.sin(lat) * np.sin(station_lat))
    station_lon = (station_lon + math.pi) % (2 * math.pi) - math.pi
    source = np.stack((np.rad2deg(lon), np.rad2deg(lat),
                       np.broadcast_to(depths[:, None], shape)), axis=-1)
    station = np.stack((np.rad2deg(station_lon), np.rad2deg(station_lat),
                        np.zeros(shape)), axis=-1)
    hav = (np.sin((station_lat - lat) / 2) ** 2 +
           np.cos(lat) * np.cos(station_lat) * np.sin((station_lon - lon) / 2) ** 2)
    actual = 2 * radius * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    return source.astype("f"), station.astype("f"), actual


def grid_axis(maximum, step):
    if not (0 < step <= maximum < math.inf):
        raise ValueError("max distance/depth and its step must be positive and finite")
    count = round(maximum / step)
    if not math.isclose(count * step, maximum):
        raise ValueError("each maximum must be an integer multiple of its grid step")
    return np.linspace(0, maximum, count + 1)


def write_samples(args, model_path):
    rng = np.random.default_rng(args.seed)
    depth_grid = grid_axis(args.max_source_depth_km, args.depth_step_km)
    distance_grid = grid_axis(args.max_distance_km, args.distance_step_km)
    near_max = min(25, args.max_distance_km)
    surface = near_max * (np.arange(100) + 0.5) / 100
    train_depth = np.sort(np.concatenate((depth_grid, rng.uniform(0, depth_grid[-1], args.extra_train_depths))))
    train_distance = np.broadcast_to(np.concatenate((distance_grid, surface)), (len(train_depth), len(distance_grid) + len(surface)))
    test_depth = np.sort(rng.uniform(0, depth_grid[-1], args.validation_depths))
    near_count = int(args.validation_pairs_per_depth * 31 / 160)
    far_count = args.validation_pairs_per_depth - near_count
    lower = min(0.01, near_max / 2)
    test_distance = np.concatenate((rng.uniform(lower, distance_grid[-1], (len(test_depth), far_count)),
                                    rng.uniform(lower, near_max, (len(test_depth), near_count))), axis=1)
    model = create_model(model_path, args.backend, args.device)
    radius = model.model.radius_of_planet
    velocity = surface_velocity(model)
    if distance_grid[-1] >= math.pi * radius or max(depth_grid[-1], 1) >= radius or min(velocity) <= 0:
        raise ValueError("TauP model must cover the requested distances and depths and have positive surface P/S speeds")
    name = args.name or Path(args.model).stem
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("model name must be a filename stem")
    result = {"radius": radius, "model": name, "backend": args.backend, "seed": args.seed,
              "depth_grid": depth_grid, "distance_grid": distance_grid, "surface_velocity": velocity}
    for split, depths, distances in (("train", train_depth, train_distance), ("test", test_depth, test_distance)):
        source, station, actual = geographic_pairs(depths, distances, radius, rng)
        labels = sample(model_path, args.backend, args.device, zip(depths, actual, np.zeros(len(depths))), args.workers)
        result.update({f"{split}_source": source, f"{split}_station": station,
                       f"{split}_distance": actual.astype("f"), f"{split}_times": labels[..., 0],
                       f"{split}_vertical_slowness": labels[..., 1]})
        print(f"{args.model}: {split} {labels.shape[0] * labels.shape[1]} pairs, "
              f"phase counts {np.isfinite(labels[..., 0]).sum(axis=(0, 1)).tolist()}", flush=True)
        if split == "test":
            receiver_depth = np.array([0.15, 0.35, 0.65, 1.0])[np.arange(len(depths)) % 4]
            buried = station.copy()
            buried[..., 2] = receiver_depth[:, None]
            rays = sample(model_path, args.backend, args.device, zip(depths, actual, receiver_depth), args.workers)
            result["test_buried_station"] = buried
            result["test_buried_times"] = rays[..., 0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="TauP built-in name, compiled NPZ, or .nd/.tvel velocity profile")
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", help="output model name, defaults to the velocity profile stem")
    parser.add_argument("--backend", choices=("obspy", "seismicx-cuda"), default="obspy")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2913)
    parser.add_argument("--max-distance-km", type=float, default=MAX_DISTANCE)
    parser.add_argument("--max-source-depth-km", type=float, default=MAX_DEPTH)
    parser.add_argument("--distance-step-km", type=float, default=DISTANCE_STEP)
    parser.add_argument("--depth-step-km", type=float, default=DEPTH_STEP)
    parser.add_argument("--extra-train-depths", type=int, default=90)
    parser.add_argument("--validation-depths", type=int, default=46)
    parser.add_argument("--validation-pairs-per-depth", type=int, default=160)
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.extra_train_depths < 0 or min(
        args.workers, args.validation_depths, args.validation_pairs_per_depth
    ) < 1:
        parser.error("output must end in .npz, counts must be positive and extra train depths must be nonnegative")

    profile = Path(args.model)
    if args.output.resolve() == profile.resolve():
        parser.error("write the samples to a different file than the TauP model")
    if profile.suffix.lower() in (".nd", ".tvel"):
        from obspy.taup.taup_create import build_taup_model

        with TemporaryDirectory() as folder:
            build_taup_model(str(profile.resolve()), output_folder=folder, verbose=False)
            write_samples(args, str(Path(folder) / f"{profile.stem}.npz"))
    else:
        write_samples(args, args.model)


if __name__ == "__main__":
    main()
