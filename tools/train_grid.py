"""Fit or export a 3-D first-arrival network from sample_grid.py labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from onnx_io import export, write_model_descriptor

PHASES = ("P", "S")


class GridTravelTime(nn.Module):
    def __init__(self, geometry, slowness, width):
        super().__init__()
        self.units_per_km = 1000 if geometry["projection"]["units"] == "m" else 1
        source = torch.as_tensor(geometry["source_bounds_km"], dtype=torch.float32)
        station = torch.as_tensor(geometry["receiver_bounds_km"], dtype=torch.float32)
        lower = torch.minimum(source[:, 0], station[:, 0])
        upper = torch.maximum(source[:, 1], station[:, 1])
        self.register_buffer("center", (lower + upper) / 2)
        self.register_buffer("scale", (upper - lower) / 2)
        self.register_buffer("source_bounds", source)
        self.register_buffer("station_bounds", station)
        self.register_buffer("slowness", torch.as_tensor(slowness, dtype=torch.float32))
        self.network = nn.Sequential(
            nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, len(PHASES)),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def in_bounds(points, bounds):
        # Allow for the rounding of large projected coordinates in float32.
        return ((points >= bounds[:, 0] - 0.001) & (points <= bounds[:, 1] + 0.001)).all(dim=1, keepdim=True)

    def forward(self, source, station):
        source = source / self.units_per_km
        station = station / self.units_per_km
        delta = station - source
        features = torch.cat(((source - self.center) / self.scale,
                              (station - self.center) / self.scale, delta / self.scale), dim=1)
        length = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        times = length * self.slowness * (2 * torch.sigmoid(self.network(features)))
        return torch.where(self.in_bounds(source, self.source_bounds) &
                           self.in_bounds(station, self.station_bounds), times, -1.0)


def read_samples(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
        slowness = torch.as_tensor(archive["slowness"], dtype=torch.float32)
        groups = []
        for split in ("train", "validation"):
            group = tuple(torch.as_tensor(archive[f"{split}_{key}"], dtype=torch.float32)
                          for key in ("source", "station", "times"))
            source, station, times = group
            if not len(source) or source.shape != (len(source), 3) or station.shape != source.shape or times.shape != (len(source), 2):
                raise ValueError(f"{split} expects source[N,3], station[N,3] and times[N,2]")
            if not all(torch.isfinite(values).all() for values in group) or torch.any(times <= 0):
                raise ValueError(f"{split} requires finite coordinates and positive travel times")
            groups.append(group)
    train, validation = groups
    sources = [set(map(tuple, group[0].tolist())) for group in groups]
    if sources[0] & sources[1]:
        raise ValueError("training and validation must use disjoint source locations")
    return metadata, slowness, train, validation


def model_coordinates(data, units_per_km):
    source, station, times = data
    return source * units_per_km, station * units_per_km, times


def fit(args):
    metadata, slowness, train, validation = read_samples(args.samples)
    args.output.mkdir(parents=True, exist_ok=True)
    name = metadata["name"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("model name must be a filename stem")
    torch.manual_seed(args.seed)
    model = GridTravelTime(metadata["geometry"], slowness, args.width).to(args.device)
    source, station, truth = (tensor.to(args.device) for tensor in model_coordinates(train, model.units_per_km))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        total = torch.zeros((), device=args.device)
        for rows in torch.randperm(len(truth), device=args.device).split(args.batch_size):
            prediction = model(source[rows], station[rows])
            loss = nn.functional.smooth_l1_loss(prediction, truth[rows], beta=0.25)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(rows)
        if (epoch + 1) % 25 == 0 or epoch + 1 == args.epochs:
            print(f"{name}: epoch {epoch + 1}/{args.epochs} loss {total.item() / len(truth):.5f}", flush=True)
    model.cpu()
    checkpoint = {
        "format": "seismicx-grid-3d-v1", "metadata": metadata, "width": args.width,
        "state": model.state_dict(), "validation": model_coordinates(validation, model.units_per_km),
        "training_pairs": len(truth), "epochs": args.epochs, "training_seed": args.seed,
    }
    path = args.output / f"{name}.pt"
    torch.save(checkpoint, path)
    export_checkpoint(checkpoint, args.output / f"{name}.onnx")


def export_checkpoint(checkpoint, output):
    if checkpoint["format"] != "seismicx-grid-3d-v1":
        raise ValueError("unsupported 3-D checkpoint format")
    meta = checkpoint["metadata"]
    geo = meta["geometry"]
    model = GridTravelTime(geo, checkpoint["state"]["slowness"], checkpoint["width"]).eval()
    model.load_state_dict(checkpoint["state"])
    source, station, truth = checkpoint["validation"]
    with torch.inference_mode():
        predicted = model(source, station)
    if not torch.isfinite(predicted).all() or torch.any(predicted < 0):
        raise ValueError("validation pairs returned unavailable or nonfinite travel times")

    source_bounds, station_bounds = geo["source_bounds_km"], geo["receiver_bounds_km"]
    outside = source[:1].clone()
    outside[:, 0] = (source_bounds[0][1] + 1) * model.units_per_km
    check = torch.cat((source[:4096], outside)), torch.cat((station[:4096], station[:1]))
    contract = {
        "version": 1, "name": output.stem, "kind": "grid_3d", "phases": PHASES,
        "projection": geo["projection"], "station_z": "depth",
        "source_depth_km": source_bounds[2], "station_depth_km": station_bounds[2],
    }
    for axis, field in enumerate(("projected_x_km", "projected_y_km")):
        bounds = source_bounds[axis], station_bounds[axis]
        contract[field] = [min(b[0] for b in bounds), max(b[1] for b in bounds)]

    parity = export(model, output, contract, check)
    errors = (predicted - truth).abs().numpy()
    phase_metrics = {
        phase: {"compared": len(truth), "mae_s": float(values.mean()),
                "p95_s": float(np.quantile(values, 0.95)), "max_s": float(values.max())}
        for phase, values in zip(PHASES, errors.T)
    }
    write_model_descriptor(output, contract, phase_metrics)
    report = {**meta, "training_pairs": checkpoint["training_pairs"], "held_out_pairs": len(truth),
              "epochs": checkpoint["epochs"], "training_seed": checkpoint["training_seed"],
              "phases": phase_metrics, "onnx_max_parity_s": parity}
    output.with_suffix(".validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")
    print(f"Saved {output} and {output.with_suffix('.model.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit, save a checkpoint and export ONNX plus model JSON")
    train.add_argument("samples", type=Path)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda:0 or mps")
    train.add_argument("--epochs", type=int, default=160)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--width", type=int, default=128)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--learning-rate", type=float, default=0.002)
    train.add_argument("--seed", type=int, default=822)
    convert = commands.add_parser("export", help="convert a saved checkpoint without retraining")
    convert.add_argument("checkpoint", type=Path)
    convert.add_argument("output", type=Path, help="destination .onnx path")
    args = parser.parse_args()
    if args.command == "train":
        if min(args.epochs, args.threads, args.width, args.batch_size) < 1 or not (0 < args.learning_rate < np.inf):
            parser.error("epochs, threads, width, batch size and learning rate must be positive")
        torch.set_num_threads(args.threads)
        fit(args)
    else:
        if args.output.suffix != ".onnx":
            parser.error("export output must end in .onnx")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        export_checkpoint(checkpoint, args.output)


if __name__ == "__main__":
    main()
