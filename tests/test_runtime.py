import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from sam3_trt.tracker import Tracker


def test_dynamic_point_bindings(monkeypatch, tmp_path):
    # Outputs come first so their sizes cannot be resolved while binding inputs.
    shapes = {
        "pred_masks": (1, -1, 3, 288, 288),
        "iou_scores": (1, -1, 3),
        "pixel_values": (1, 3, 1008, 1008),
        "input_points": (1, -1, -1, 2),
        "input_labels": (1, -1, -1),
    }
    trt = Mock()
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    trt.nptype.side_effect = lambda name: np.int64 if name == "input_labels" else np.float32
    engine = trt.Runtime.return_value.deserialize_cuda_engine.return_value
    engine.num_io_tensors = len(shapes)
    engine.get_tensor_name.side_effect = list(shapes)
    engine.get_tensor_shape.side_effect = shapes.__getitem__
    engine.get_tensor_dtype.side_effect = lambda name: name
    context = engine.create_execution_context.return_value
    stream = SimpleNamespace(device="cpu", cuda_stream=42)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    use_stream = Mock(side_effect=nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr("sam3_trt.runtime._preprocess", lambda rgb, device: torch.tensor(0.0))
    plan = tmp_path / "tracker.plan"
    plan.touch()
    tracker = Tracker(plan, "points")

    def resolve(name):
        context.set_input_shape.assert_any_call("input_points", (1, n, m, 2))
        context.set_input_shape.assert_any_call("input_labels", (1, n, m))
        if name in ("input_points", "input_labels"):
            return (1, n, m, *shapes[name][3:])
        return tuple(n if dim == -1 else dim for dim in shapes[name])

    def execute(handle):
        assert handle == stream.cuda_stream
        rebound = 0
        for name, buf in tracker.buffers.items():
            assert buf.shape == resolve(name)
            if name not in previous or previous[name].shape != buf.shape:
                rebound += 1
                context.set_tensor_address.assert_any_call(name, buf.data_ptr())
            else:
                assert previous[name] is buf
        assert context.set_tensor_address.call_count == rebound
        assert tracker.buffers["input_labels"].dtype == torch.int64
        assert tracker.buffers["input_labels"].eq(label).all()
        tracker.buffers["pred_masks"].zero_()
        tracker.buffers["iou_scores"].zero_()
        return True

    context.get_tensor_shape.side_effect = resolve
    context.execute_async_v3.side_effect = execute
    rgb = np.zeros((4, 4, 3), np.uint8)
    for n, m, label in ((1, 1, 1), (1, 2, 1), (2, 2, 1), (2, 2, 0), (1, 1, 1)):
        context.reset_mock()
        use_stream.reset_mock()
        previous = tracker.buffers.copy()
        tracker.segment(rgb, [[(1, 2, label)] * m for _ in range(n)])
        use_stream.assert_called_once_with(stream)
        context.execute_async_v3.assert_called_once()
