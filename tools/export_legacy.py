"""Export the workspace's PINNTravelTime checkpoints without changing their math."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from onnx_io import export, write_model_descriptor


class LegacyTravelTime(nn.Module):
    def __init__(self, state):
        super().__init__()
        hidden = state["net_merge.0.weight"].shape[0]
        n_phases = state["net_merge.14.weight"].shape[0]
        layers = [nn.Linear(6, hidden), nn.Tanh()]
        for _ in range(6):
            layers.extend((nn.Linear(hidden, hidden), nn.Tanh()))
        layers.extend((nn.Linear(hidden, n_phases), nn.Softplus()))
        self.net_merge = nn.Sequential(*layers)
        self.load_state_dict(state, strict=True)

    def forward(self, source, station):
        return self.net_merge(torch.cat((station, source), dim=-1) / 1000.0) * 10.0


class CombinedTravelTime(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, source, station):
        return torch.cat([model(source, station) for model in self.models], dim=-1)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state"]
    model = LegacyTravelTime(state)
    count = state["net_merge.14.weight"].shape[0]
    phases = {2: ["P", "S"], 4: ["Pg", "Sg", "Pn", "Sn"]}[count]
    metadata = checkpoint["meta"]["projection_meta"]
    if metadata["projection"].upper() != "AEQD":
        raise ValueError("unsupported training projection")
    station_mode = metadata.get("station_z_mode", "zero")
    station_z = {"zero": "zero", "elev(negative)": "depth", "elev": "elevation"}[station_mode]
    projection = {"type": "aeqd", "units": "km", "lon0": metadata["lon0"], "lat0": metadata["lat0"]}
    return model, phases, projection, station_z, metadata.get("xy_km_limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--combine", type=Path, action="append", default=[],
                        help="include another checkpoint with the same coordinates and disjoint phase columns")
    args = parser.parse_args()
    paths = [args.checkpoint, *args.combine]
    checkpoints = [read_checkpoint(path) for path in paths]
    model, phases, projection, station_z, limit = checkpoints[0]
    models = [model]
    limits = [limit] if limit is not None else []
    for other, columns, other_projection, other_z, other_limit in checkpoints[1:]:
        if other_projection != projection or other_z != station_z or set(phases).intersection(columns):
            raise ValueError("checkpoints must use the same coordinates and disjoint phase columns")
        models.append(other)
        phases.extend(columns)
        if other_limit is not None:
            limits.append(other_limit)
    if args.combine:
        model = CombinedTravelTime(models)
    contract = {
        "version": 1, "name": args.output.stem, "kind": "legacy_pinn", "phases": phases,
        "projection": projection, "station_z": station_z,
        "source_checkpoints": [path.name for path in paths],
    }
    if limits:
        contract["training_xy_km_limit"] = min(limits)
    rng = np.random.default_rng(394)
    source = rng.uniform([-650, -800, 0], [650, 800, 70], (512, 3))
    station = rng.uniform([-650, -800, -4], [650, 800, 0], (512, 3))
    if station_z == "zero":
        station[:, 2] = 0
    elif station_z == "elevation":
        station[:, 2] *= -1
    error = export(model, args.output, contract, (source, station))
    write_model_descriptor(args.output, contract)
    print(f"{args.output}: max PyTorch / ONNX difference {error:.6g} s")


if __name__ == "__main__":
    main()
