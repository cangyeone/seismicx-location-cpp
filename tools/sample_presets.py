"""Sample a layered velocity model using 3D geographic source/station pairs."""
import argparse
import math
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="TauP built-in model name or custom NPZ")
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("obspy", "seismicx-cuda"), default="obspy")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2913)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    depth_grid = np.arange(0, MAX_DEPTH + DEPTH_STEP, DEPTH_STEP)
    distance_grid = np.arange(0, MAX_DISTANCE + DISTANCE_STEP, DISTANCE_STEP)
    surface = np.linspace(0.125, 24.875, 100)
    train_depth = np.sort(np.concatenate((depth_grid, rng.uniform(0, MAX_DEPTH, 90))))
    train_distance = np.broadcast_to(np.concatenate((distance_grid, surface)), (len(train_depth), len(distance_grid) + len(surface)))
    test_depth = np.sort(rng.uniform(0, MAX_DEPTH, 46))
    test_distance = np.concatenate((rng.uniform(0.01, MAX_DISTANCE, (len(test_depth), 129)),
                                    rng.uniform(0.01, 25, (len(test_depth), 31))), axis=1)
    model = create_model(args.model, args.backend, args.device)
    radius = model.model.radius_of_planet
    result = {"radius": radius, "model": Path(args.model).stem, "backend": args.backend, "seed": args.seed,
              "depth_grid": depth_grid, "distance_grid": distance_grid, "surface_velocity": surface_velocity(model)}
    for split, depths, distances in (("train", train_depth, train_distance), ("test", test_depth, test_distance)):
        source, station, actual = geographic_pairs(depths, distances, radius, rng)
        labels = sample(args.model, args.backend, args.device, zip(depths, actual, np.zeros(len(depths))), args.workers)
        result.update({f"{split}_source": source, f"{split}_station": station,
                       f"{split}_distance": actual.astype("f"), f"{split}_times": labels[..., 0],
                       f"{split}_vertical_slowness": labels[..., 1]})
        print(f"{args.model}: {split} {labels.shape[0] * labels.shape[1]} pairs, "
              f"phase counts {np.isfinite(labels[..., 0]).sum(axis=(0, 1)).tolist()}", flush=True)
        if split == "test":
            receiver_depth = np.array([0.15, 0.35, 0.65, 1.0])[np.arange(len(depths)) % 4]
            buried = station.copy()
            buried[..., 2] = receiver_depth[:, None]
            rays = sample(args.model, args.backend, args.device, zip(depths, actual, receiver_depth), args.workers)
            result["test_buried_station"] = buried
            result["test_buried_times"] = rays[..., 0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)


if __name__ == "__main__":
    main()
