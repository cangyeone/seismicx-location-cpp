"""ONNX ABI shared by the checkpoint exporter and TauP trainer."""
import json
from pathlib import Path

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
    np.testing.assert_allclose(actual, expected, atol=0.002, rtol=2e-5)
    return float(np.max(np.abs(actual - expected)))
