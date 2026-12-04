"""Train a 2D travel-time network and fuse the 3D-to-2D geometry into ONNX."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from onnx_io import export, write_model_descriptor
from taup_samples import PHASES


class TravelTime2D(nn.Module):
    def __init__(self, max_distance, max_depth, slopes, surface_velocity):
        super().__init__()
        self.max_distance = max_distance
        self.max_depth = max_depth
        self.register_buffer("slopes", torch.as_tensor(slopes, dtype=torch.float32))
        p, s = surface_velocity
        self.register_buffer("vertical_scale", torch.tensor([1 / p, 1 / s] * 3, dtype=torch.float32))
        self.network = nn.Sequential(nn.Linear(8, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                     nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                     nn.Linear(96, 2 * len(PHASES)))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, distance, depth):
        r = torch.sqrt(distance.square() + depth.square())
        features = torch.cat((distance / self.max_distance, depth / self.max_depth,
                              r / self.max_distance, torch.log1p(distance) / 6,
                              torch.log1p(r) / 6, depth / (1 + r),
                              torch.relu(depth - 15) / self.max_depth,
                              torch.relu(depth - 20) / self.max_depth), dim=-1)
        baseline = torch.cat((r.expand(-1, 4), distance.expand(-1, 2)), dim=-1)
        residual, raw_slowness = self.network(features).split(len(PHASES), dim=-1)
        return torch.clamp_min(baseline * self.slopes + residual, 0), torch.tanh(raw_slowness) * self.vertical_scale


class GeographicTravelTime(nn.Module):
    def __init__(self, net, radius, support, depth_step, distance_step, units):
        super().__init__()
        self.net = net
        self.radius = radius
        self.depth_step = depth_step
        self.distance_step = distance_step
        self.nz, self.nr, nphase = support.shape
        self.register_buffer("support", torch.as_tensor(support.reshape(-1, nphase).astype("f")))
        self.units = units

    def local_sphere(self, point):
        xy = point[:, :2] / (self.radius * (1000 if self.units == "m" else 1))
        angle = torch.sqrt(torch.sum(xy.square(), dim=-1, keepdim=True))
        ratio = torch.where(angle > 1e-6, torch.sin(angle) / torch.clamp_min(angle, 1e-12),
                            1 - angle.square() / 6)
        return torch.cat((xy * ratio, torch.cos(angle)), dim=-1)

    def forward(self, source, station):
        if self.units == "degrees":
            source_lat = source[:, 1:2] * (math.pi / 180)
            station_lat = station[:, 1:2] * (math.pi / 180)
            delta_lat = (station[:, 1:2] - source[:, 1:2]) * (math.pi / 180)
            delta_lon = torch.abs(station[:, :1] - source[:, :1])
            delta_lon = torch.minimum(delta_lon, 360 - delta_lon) * (math.pi / 180)
            hav = torch.sin(delta_lat / 2).square()
            hav = hav + torch.cos(source_lat) * torch.cos(station_lat) * torch.sin(delta_lon / 2).square()
        else:
            hav = torch.sum((self.local_sphere(source) - self.local_sphere(station)).square(),
                            dim=-1, keepdim=True) / 4
        distance = 2 * self.radius * torch.asin(torch.sqrt(torch.clamp(hav, 0, 1)))
        depth = source[:, 2:3] / (1000 if self.units == "m" else 1)
        values, slowness = self.net(distance, depth)
        station_depth = station[:, 2:3] / (1000 if self.units == "m" else 1)
        values = values - station_depth * slowness
        # For short direct paths, restore the finite depth-change curvature of a
        # straight ray in the top layer after applying the tangent correction.
        r = torch.sqrt(distance.square() + depth.square())
        shifted = torch.sqrt(distance.square() + (depth - station_depth).square())
        remainder = shifted - r + station_depth * depth / torch.clamp_min(r, 1e-6)
        weight = torch.clamp((8 - r) / 4, 0, 1)
        direct = values[:, :4] + (weight * remainder) * self.net.vertical_scale[:4]
        values = torch.clamp_min(torch.cat((direct, values[:, 4:]), dim=-1), 0)
        # Nearest grid cell for ray existence. A tiny tolerance covers float32 geodesy at the edge.
        valid = (distance <= self.net.max_distance + 0.005) & (depth >= 0) & (depth <= self.net.max_depth)
        valid = valid & (station_depth >= -3) & (station_depth <= 1)
        rz = torch.floor(depth / self.depth_step + 0.5).long().flatten().clamp(0, self.nz - 1)
        rr = torch.floor(distance / self.distance_step + 0.5).long().flatten().clamp(0, self.nr - 1)
        available = self.support[rz * self.nr + rr] > 0
        return torch.where(valid & available, values, -1.0)


def fit(data, epochs, seed, device):
    torch.manual_seed(seed)
    train_times = data["train_times"].reshape(-1, len(PHASES))
    distance = torch.as_tensor(data["train_distance"].reshape(-1, 1), device=device)
    depth = torch.as_tensor(data["train_source"][..., 2].copy().reshape(-1, 1), device=device)
    valid = torch.as_tensor(np.isfinite(train_times), device=device)
    times = torch.as_tensor(np.where(np.isfinite(train_times), train_times, 0), device=device)
    vertical = torch.as_tensor(data["train_vertical_slowness"].reshape(-1, len(PHASES)), device=device)
    slopes = np.array([1 / 6.2, 1 / 3.55, 1 / 6.0, 1 / 3.5, 1 / 8.05, 1 / 4.5])
    # Estimate the Pn/Sn horizontal slowness from adjacent rays on the same depth row.
    grids = data["train_times"][:, :len(data["distance_grid"]), 4:]
    step = float(data["distance_grid"][1])
    for j in range(2):
        pairs = grids[:, :, j]
        with np.errstate(invalid="ignore"):
            grad = np.diff(pairs, axis=1) / step
        good = np.isfinite(grad)
        if good.any():
            slopes[4 + j] = np.median(grad[good])
    net = TravelTime2D(float(data["distance_grid"][-1]), float(data["depth_grid"][-1]),
                       slopes, data["surface_velocity"]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00012)
    weights = valid.sum(0).clamp_min(1).float().reciprocal()
    weights /= weights.mean()
    near_weight = 1 + (distance < 24) * 0.65
    for epoch in range(epochs):
        running_loss = torch.zeros((), device=device)
        for rows in torch.randperm(len(times), device=device).split(1024):
            predicted, vertical_pred = net(distance[rows], depth[rows])
            error = torch.nn.functional.smooth_l1_loss(predicted, times[rows], reduction="none", beta=0.1)
            vertical_error = torch.nn.functional.smooth_l1_loss(
                vertical_pred, vertical[rows], reduction="none", beta=0.015)
            loss = ((error + vertical_error * 1.5) * valid[rows] * weights * near_weight[rows]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * len(rows)
        scheduler.step()
        if (epoch + 1) % 25 == 0 or epoch + 1 == epochs:
            print(f"{str(data['model'])}: epoch {epoch + 1} loss {running_loss / len(times):.5f}", flush=True)
    return net.cpu().eval()


def spherical_aeqd(points, radius, lon0, lat0, units):
    lon, lat = np.deg2rad(points[:, :2].astype("d")).T
    lon0, lat0 = np.deg2rad([lon0, lat0])
    delta = lon - lon0
    e = np.cos(lat) * np.sin(delta)
    n = np.sin(lat) * np.cos(lat0) - np.cos(lat) * np.sin(lat0) * np.cos(delta)
    u = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(delta)
    tangent = np.hypot(e, n)
    scale = radius * np.arctan2(tangent, u) / np.maximum(tangent, 1e-14)
    xyz = np.stack((e * scale, n * scale, points[:, 2]), axis=-1)
    return (xyz * (1000 if units == "m" else 1)).astype("f")


def summarize(values, truth):
    metrics = {}
    for j, phase in enumerate(PHASES):
        observed = np.isfinite(truth[:, j])
        predicted = values[:, j] >= 0
        use = observed & predicted
        errors = np.abs(values[use, j] - truth[use, j])
        metrics[phase] = {"taup_valid": int(observed.sum()), "compared": int(use.sum()),
                          "false_available": int((predicted & ~observed).sum()),
                          "false_unavailable": int((~predicted & observed).sum())}
        if errors.size:
            metrics[phase].update(mae_s=float(errors.mean()), p95_s=float(np.quantile(errors, 0.95)),
                                  max_s=float(errors.max()))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", help="PyTorch training device, e.g. cuda:0")
    parser.add_argument("--seed", type=int, default=822)
    parser.add_argument("--projection", action="append", choices=("geographic", "aeqd-km", "aeqd-m"),
                        help="export selected variants; defaults to all three")
    parser.add_argument("--center", type=float, nargs=2, default=(102.5, 27.5), metavar=("LON", "LAT"),
                        help="AEQD projection center")
    checkpoint_options = parser.add_mutually_exclusive_group()
    checkpoint_options.add_argument("--checkpoint", type=Path, help="also save the trained 2-D network")
    checkpoint_options.add_argument("--from-checkpoint", type=Path, help="export saved weights using the same samples NPZ")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1 or not (-180 <= args.center[0] <= 180 and -90 <= args.center[1] <= 90):
        parser.error("epochs and threads must be positive, and center must contain valid longitude and latitude")
    if args.checkpoint and args.checkpoint.resolve() == args.samples.resolve():
        parser.error("write the checkpoint to a different file than the samples")
    torch.set_num_threads(args.threads)
    with np.load(args.samples, allow_pickle=False) as archive:
        data = dict(archive.items())
    name, radius = str(data["model"]), float(data["radius"])
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("model name must be a filename stem")
    depth, distance = data["depth_grid"], data["distance_grid"]
    sampled_depth = data["train_source"][:, 0, 2]
    depth_rows = np.searchsorted(sampled_depth, depth.astype(sampled_depth.dtype))
    support = np.isfinite(data["train_times"][depth_rows, :len(distance)])
    if args.checkpoint or args.from_checkpoint:
        digest = sha256(args.samples.read_bytes()).hexdigest()
    if args.from_checkpoint:
        saved = torch.load(args.from_checkpoint, map_location="cpu", weights_only=True)
        if saved["format"] != "seismicx-taup-2d-v1" or saved["sample_sha256"] != digest:
            raise ValueError("the checkpoint requires the original samples NPZ")
        state = saved["state"]
        net = TravelTime2D(float(distance[-1]), float(depth[-1]), state["slopes"], data["surface_velocity"])
        net.load_state_dict(state)
        seed, epochs = saved["seed"], saved["epochs"]
    else:
        seed, epochs = args.seed, args.epochs
        net = fit(data, epochs, seed, torch.device(args.device))
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"format": "seismicx-taup-2d-v1", "sample_sha256": digest,
                        "state": net.state_dict(), "epochs": epochs, "seed": seed}, args.checkpoint)
    source, station = (data["test_" + key].reshape(-1, 3) for key in ("source", "station"))
    truth = data["test_times"].reshape(-1, len(PHASES))
    buried = data["test_buried_station"].reshape(-1, 3)
    buried_truth = data["test_buried_times"].reshape(-1, len(PHASES))
    report = {"model": name, "label_solver": str(data["backend"]), "sampling_seed": int(data["seed"]),
              "training_seed": seed, "epochs": epochs, "training_pairs": int(data["train_distance"].size),
              "held_out_pairs": len(source), "distance_km": [0, float(distance[-1])],
              "source_depth_km": [0, float(depth[-1])],
              "buried_receiver_depth_km": [float(buried[:, 2].min()), float(buried[:, 2].max())],
              "variants": {}}
    variants = dict.fromkeys(args.projection or ("geographic", "aeqd-km", "aeqd-m"))
    for variant in variants:
        units = {"geographic": "degrees", "aeqd-km": "km", "aeqd-m": "m"}[variant]
        projection = {"type": "geographic", "units": units}
        points = source, station
        buried_points = source, buried
        suffix = ""
        if units != "degrees":
            lon0, lat0 = args.center
            projection = {"type": "aeqd", "units": units, "lon0": lon0, "lat0": lat0, "radius_km": radius}
            points = tuple(spherical_aeqd(p, radius, lon0, lat0, units) for p in points)
            buried_points = points[0], spherical_aeqd(buried, radius, lon0, lat0, units)
            suffix = f"-aeqd-{units}"
        preset = name + suffix
        contract = {"version": 1, "name": preset, "kind": "taup_2d", "phases": PHASES,
                    "projection": projection, "station_z": "depth", "station_depth_km": [-3, 1],
                    "station_depth_correction": "local ray slowness and shallow direct-path geometry",
                    "source_depth_km": report["source_depth_km"], "distance_km": report["distance_km"],
                    "taup_model": name, "label_solver": report["label_solver"], "earth_radius_km": radius}
        model = GeographicTravelTime(net, radius, support, float(depth[1]), float(distance[1]), units).eval()
        with torch.inference_mode():
            values = model(*(torch.from_numpy(p) for p in points)).numpy()
            buried_values = model(*(torch.from_numpy(p) for p in buried_points)).numpy()
        check = tuple(np.concatenate((a, b)) for a, b in zip(points, buried_points))
        output = args.output / f"{preset}.onnx"
        ort_max = export(model, output, contract, check)
        phase_metrics = summarize(values, truth)
        write_model_descriptor(output, contract, phase_metrics)
        report["variants"][preset] = {"onnx_max_parity_s": ort_max, "phases": phase_metrics,
                                      "buried_receiver_phases": summarize(buried_values, buried_truth)}
    (args.output / f"{name}.validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
