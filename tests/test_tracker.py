import numpy as np
import pytest
import torch

from sam3_trt.tracker import Tracker, _prompts


def test_tracker_coordinates_and_padding():
    size = (504, 252)
    boxes = _prompts("box", [(10, 15, 30, 20)], size)
    assert boxes["input_boxes"].tolist() == [[[20, 60, 60, 80]]]
    clicks = [[(10, 15, 1), (20, 10, 0)], [(30, 20, 1)]]
    points = _prompts("points", clicks, size)
    assert points["input_points"].tolist() == [[[[20, 60], [40, 40]], [[60, 80], [60, 80]]]]
    assert points["input_labels"].tolist() == [[[1, 0], [1, 1]]]
    assert points["input_labels"].dtype == torch.int64

    for bad in ([], [[]], [[(1, 2, 3)]], [[(1, 2, 1)] * 33]):
        with pytest.raises(ValueError):
            _prompts("points", bad, size)
    with pytest.raises(ValueError):
        _prompts("box", [(0, 0, 1, 1)] * 33, size)


def test_best_mask_and_overlap_order():
    tracker = Tracker.__new__(Tracker)
    tracker.stream, tracker.mode, tracker.mask_threshold = None, "box", 0.3
    masks = torch.full((1, 2, 3, 1, 4), -5.0)
    masks[0, 0, 2, 0, :2] = 1
    masks[0, 1, 0, 0, 1:3] = 1
    tracker._run = lambda *args, **kwargs: {
        "pred_masks": masks, "iou_scores": torch.tensor([[[0.1, 0.3, 0.8], [0.7, 0.3, 0.2]]])
    }
    labels = tracker.segment(np.zeros((1, 4, 3), np.uint8), [(0, 0, 2, 1), (1, 0, 3, 1)])
    np.testing.assert_array_equal(labels, [[1, 1, 2, 0]])
