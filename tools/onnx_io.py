"""ONNX ABI shared by the checkpoint exporter and TauP trainer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort
import numpy as np
import torch


def export(model, path, metadata, check_inputs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    inputs = tuple(torch.as_tensor(a, dtype=torch.float32) for a in check_inputs)
    with torch.inference_mode():
        expected = model(*inputs).numpy()
    with TemporaryDirectory(dir=path.parent) as folder:
        candidate = Path(folder) / path.name
        parity = checked_export(model, candidate, metadata, inputs, expected)
        candidate.replace(path)
    return parity


def checked_export(model, path, metadata, inputs, expected):
    torch.onnx.export(
        model, inputs, path, dynamo=False, opset_version=17,
        input_names=["source", "station"], output_names=["travel_time_s"],
        dynamic_axes={name: {0: "pairs"} for name in ("source", "station", "travel_time_s")},
    )
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"seismicx.model": json.dumps(metadata, separators=(",", ":"))})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    feed = dict(zip(("source", "station"), (a.numpy() for a in inputs)))
    actual = session.run(None, feed)[0]
    np.testing.assert_array_equal(actual < 0, expected < 0)
    np.testing.assert_allclose(actual, expected, atol=0.002, rtol=2e-5, equal_nan=False)
    return float(np.max(np.abs(actual - expected)))


def write_model_descriptor(path, metadata, phase_metrics=None):
    """Write the model contract consumed by the locator, beside the ONNX."""
    path = Path(path)
    domain = {field: metadata[field] for field in (
        "distance_km", "source_depth_km", "station_depth_km", "projected_x_km", "projected_y_km")
              if field in metadata}
    if "training_xy_km_limit" in metadata:
        domain["projected_xy_limit_km"] = metadata["training_xy_km_limit"]
    metrics = phase_metrics or {}
    phase_mae = {phase: metrics.get(phase, {}).get("mae_s") for phase in metadata["phases"]}
    comparable = [(metrics[phase]["compared"], error) for phase, error in phase_mae.items() if error is not None]
    count = sum(n for n, _ in comparable)
    overall = sum(n * error for n, error in comparable) / count if count else None
    descriptor = {"version": 1, "onnx": path.name, "domain": domain,
                  "travel_time_error_s": {"mae": overall, "phase_mae": phase_mae},
                  "projection": metadata["projection"], "station_z": metadata["station_z"],
                  "phases": list(metadata["phases"])}
    path.with_suffix(".model.json").write_text(json.dumps(descriptor, indent=2) + "\n")
