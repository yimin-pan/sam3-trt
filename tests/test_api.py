"""Exercise the public NumPy API without a GPU or TensorRT installation."""

import builtins
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from sam3_trt import Detector, Tracker


@pytest.fixture
def bindings(monkeypatch):
    module = Mock()
    monkeypatch.setitem(sys.modules, "_sam3_trt", module)
    monkeypatch.setattr("sam3_trt.api.load_tokenizer", lambda path: lambda text: text)
    return module


def test_missing_bindings_explain_installation(monkeypatch):
    monkeypatch.setitem(sys.modules, "_sam3_trt", None)
    with pytest.raises(ImportError, match=r"C\+\+ runtime.*pip install"):
        Detector("pcs.plan", "tokenizer.json")
    with pytest.raises(ImportError, match=r"C\+\+ runtime.*pip install"):
        Tracker("box.plan", "box")


def test_missing_native_library_reports_original_error(monkeypatch):
    load = builtins.__import__

    def missing_library(name, *args, **kwargs):
        if name == "_sam3_trt":
            raise ImportError("libnvinfer.so.10: cannot open shared object file")
        return load(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_library)
    with pytest.raises(ImportError, match=r"libnvinfer\.so\.10.*library path"):
        Tracker("box.plan", "box")


def test_public_detector(bindings):
    detector = Detector("pcs.plan", "tokenizer.json")
    bindings.PCS.assert_called_once_with("pcs.plan", 0.5, 0.5, "")
    model = bindings.PCS.return_value
    crop = np.array([[255, 255]], np.uint8)
    model.instances_many.return_value = [[((1, 1, 2, 1), crop, .75)]]
    rgb = np.zeros((2, 3, 3), np.uint8)
    masks, scores = detector.instances(rgb[:, ::-1], "cat")
    assert model.instances_many.call_args.args[0].flags.c_contiguous
    np.testing.assert_array_equal(masks, [[[0, 0, 0], [0, 255, 255]]])
    np.testing.assert_array_equal(scores, [.75])
    detector.segment(rgb, "cat", threshold=.6)
    model.segment.assert_called_once_with(rgb, "cat", .6)


@pytest.mark.parametrize("bad", [-.1, 1.1, float("nan")])
def test_invalid_thresholds_never_reach_cuda(bindings, bad):
    detector = Detector("pcs.plan", "tokenizer.json")
    rgb = np.zeros((2, 3, 3), np.uint8)
    for operation in (detector.instances, detector.segment):
        with pytest.raises(ValueError, match="Threshold"):
            operation(rgb, "cat", threshold=bad)
    with pytest.raises(ValueError, match="Threshold"):
        Tracker("box.plan", "box", mask_threshold=bad)
    assert not bindings.PCS.return_value.method_calls
    bindings.Boxes.assert_not_called()


@pytest.mark.parametrize("mode", ["points", "refine"])
def test_tracker_checks_plan_and_inputs(bindings, mode):
    model = bindings.Points.return_value
    model.is_refinement = mode != "refine"
    with pytest.raises(ValueError, match=mode):
        Tracker("wrong.plan", mode)
    model.is_refinement = mode == "refine"
    tracker = Tracker("correct.plan", mode)
    rgb = np.zeros((2, 3, 3), np.uint8)
    clicks = [[(1, 1, 1)]]
    with pytest.raises(ValueError, match="positive"):
        tracker.segment(rgb, clicks, prompt_size=(-1, 2))
    with pytest.raises(ValueError, match="prior"):
        tracker.segment(rgb, clicks, prior=np.empty((0, 3)))
    tracker.segment(rgb, clicks)
    model.segment.assert_called_once_with(rgb, clicks, (3, 2), None)
