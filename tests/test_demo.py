from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from examples import demo


def test_window_controls_and_rejected_prompts():
    image = np.zeros((60, 80, 3), np.uint8)
    calls = []

    def predict(mode, text, objects, size):
        assert size == (80, 60)
        if text == "bad":
            raise ValueError("Rejected input")
        calls.append((mode, text, objects))
        if mode <= 2 or objects:
            return np.ones((30, 40), np.uint8)

    viewer = demo.Viewer(image, predict, demo.INSTANCES, "cat")
    assert viewer.render()[0, 0].any()
    for key in "tred q4x\b\ntbad\ntdog\x1b2":
        assert viewer.key(ord(key))
    assert calls[-1] == (demo.SEMANTIC, "red q4", ())
    assert viewer.render()[0, 0].tolist() == [0, 115, 0]
    viewer.key(ord("3"))
    viewer.mouse(cv2.EVENT_LBUTTONDOWN, 50, 40, 0)
    viewer.mouse(cv2.EVENT_LBUTTONUP, 10, 15, 0)
    assert not viewer.objects
    viewer.key(13)
    assert viewer.objects == ((10, 15, 50, 40),)
    viewer.key(ord("4"))
    assert viewer.mode == demo.POINTS and not viewer.objects
    viewer.mouse(cv2.EVENT_LBUTTONDOWN, 50, 70, 0)  # Below the image.
    viewer.mouse(cv2.EVENT_LBUTTONDOWN, 20, 25, 0)
    viewer.mouse(cv2.EVENT_LBUTTONDOWN, 25, 25, cv2.EVENT_FLAG_SHIFTKEY)
    viewer.key(13)
    viewer.mouse(cv2.EVENT_LBUTTONDOWN, 40, 35, 0)
    assert calls[-1][2] == (((20, 25, 1), (25, 25, 0)), ((40, 35, 1),))
    assert viewer.render().shape == (142, 600, 3)
    viewer.key(ord("r"))
    assert not viewer.objects and not viewer.overlay.any()
    viewer.key(ord("1"))
    assert calls[-1] == (demo.INSTANCES, "red q4", ())
    assert not viewer.key(ord("q"))


def test_plan_switching(monkeypatch, tmp_path):
    args = SimpleNamespace(plan=tmp_path / "pcs", box_plan=tmp_path / "box",
                           points_plan=tmp_path / "points", tokenizer=tmp_path / "tokenizer")
    args.box_plan.touch()
    image = np.zeros((20, 20, 3), np.uint8)
    models = demo.Models(args, image)
    assert models.initial_mode() == demo.BOXES
    monkeypatch.setattr(demo, "Tracker", lambda *args: SimpleNamespace(segment=lambda *a, **kw: image[..., 0]))
    viewer = demo.Viewer(image, models.predict, models.initial_mode(), "cat")
    viewer.mouse(cv2.EVENT_LBUTTONDOWN, 1, 2, 0)
    viewer.mouse(cv2.EVENT_LBUTTONUP, 8, 9, 0)
    viewer.key(13)
    previous = models.model
    viewer.key(ord("4"))
    assert "Missing plan" in viewer.error and viewer.mode == demo.BOXES
    assert viewer.objects == ((1, 2, 8, 9),)
    assert models.model is previous

    args.plan.touch()
    monkeypatch.setattr(demo, "Detector", lambda *args, **kwargs: SimpleNamespace(
        labels=lambda *args: None, semantic=lambda *args: None,
    ))
    viewer.key(ord("1"))
    detector = models.model
    assert detector is not previous
    viewer.key(ord("2"))
    assert models.model is detector and viewer.mode == demo.SEMANTIC


def test_headless_modes(tmp_path):
    models = Mock(rgb=np.zeros((20, 40, 3), np.uint8))
    models.predict.return_value = np.array([[0, 5, 3]], np.uint8)
    args = SimpleNamespace(prompt="cat", output=tmp_path / "mask.png", interactive=False)
    demo.save_masks(args, models)
    models.predict.assert_called_once_with(demo.INSTANCES, "cat", (), (40, 20))
    np.testing.assert_array_equal(cv2.imread(str(args.output), cv2.IMREAD_GRAYSCALE), [[0, 255, 255]])

    models.reset_mock()
    demo.benchmark(models, "cat")
    assert [call.args[0] for call in models.predict.call_args_list] == [
        mode for mode in (1, 2, 3, 4) for _ in range(101)
    ]
