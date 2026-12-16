"""Optional GPU integration tests for the same shared library used by C++."""

import os
from pathlib import Path

import numpy as np
import pytest

from sam3_trt import MODEL_DIRS


def plan(mode):
    name = "SAM3_PLAN" if mode == "pcs" else f"SAM3_{mode.upper()}_PLAN"
    path = Path(os.environ.get(name, MODEL_DIRS[mode] / "trt/model.plan"))
    if name not in os.environ and not path.is_file():
        pytest.skip(f"Set {name} or build {mode}")
    return path


@pytest.fixture(scope="module")
def native():
    pytest.importorskip("_sam3_trt", exc_type=ModuleNotFoundError)
    import sam3_trt

    return sam3_trt


@pytest.fixture(scope="module")
def rgb():
    import cv2

    path = Path(__file__).resolve().parents[1] / "assets/example.png"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="module")
def detector(native):
    tokenizer = os.environ.get("SAM3_TOKENIZER", MODEL_DIRS["pcs"] / "onnx/tokenizer.json")
    return native.Detector(plan("pcs"), tokenizer)


def assert_mask_agreement(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.uint8
    union = np.count_nonzero(actual | expected)
    assert np.count_nonzero(actual & expected) >= 0.98 * union


def test_detector_matches_reference(native, rgb):
    path = plan("pcs")
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from sam3_trt.pcs import Detector as ReferenceDetector

    tokenizer = os.environ.get("SAM3_TOKENIZER", MODEL_DIRS["pcs"] / "onnx/tokenizer.json")
    prompts = ("cat", "dog")
    reference = ReferenceDetector(path, tokenizer)
    expected = [reference.instances(rgb, text) for text in prompts]
    del reference  # Avoid keeping two copies of the plan resident on Jetson.
    torch.cuda.empty_cache()
    model = native.Detector(path, tokenizer)
    for text, (masks, scores) in zip(prompts, expected):
        actual, confidence = model.instances(rgb, text)
        np.testing.assert_allclose(confidence, scores, atol=0.02, rtol=0)
        assert actual.shape == masks.shape
        for a, b in zip(actual, masks):
            assert_mask_agreement(a, b)


@pytest.mark.parametrize("mode", ["box", "points"])
def test_tracker_matches_reference(native, rgb, mode):
    path = plan(mode)
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from sam3_trt.tracker import Tracker as ReferenceTracker

    prompts = [[(493, 205, 1), (410, 241, 0)]] if mode == "points" else [(335, 179, 454, 313)]
    reference = ReferenceTracker(path, mode)
    expected = reference.segment(rgb, prompts)
    del reference
    torch.cuda.empty_cache()
    assert expected.any()
    assert_mask_agreement(native.Tracker(path, mode).segment(rgb, prompts), expected)


def test_crops_scores_overlaps_and_ownership(detector, rgb):
    masks, scores = detector.instances(rgb, "cat")
    assert len(scores) == len(masks) > 0
    assert np.all(scores > 0.5) and np.all(scores <= 1)
    assert masks.dtype == np.uint8
    assert (np.count_nonzero(masks, axis=0) > 1).any()

    crops = detector.crops(rgb, "cat")
    union, count = detector.segment(rgb, "cat")
    assert count == len(crops) == len(masks)
    np.testing.assert_array_equal(union, masks.max(axis=0))
    # A later call must not invalidate an earlier crop's NumPy storage.
    empty, none = detector.instances(rgb, "cat", threshold=1)
    assert empty.shape == (0, *rgb.shape[:2]) and none.shape == (0,)
    background, zero = detector.segment(rgb, "cat", threshold=1)
    assert zero == 0 and not background.any()
    for item, mask, score in zip(crops, masks, scores):
        x, y, w, h = item.bbox
        np.testing.assert_array_equal(item.mask, mask[y : y + h, x : x + w])
        assert item.mask.sum() == mask.sum()
        assert item.score == pytest.approx(score)
        if item.mask.size:
            assert item.mask[[0, -1]].any(axis=1).all()
            assert item.mask[:, [0, -1]].any(axis=0).all()

    threshold = float(np.median(scores))
    selected, kept = detector.instances(rgb, "cat", threshold=threshold)
    np.testing.assert_array_equal(selected, masks[scores > threshold])
    np.testing.assert_allclose(kept, scores[scores > threshold])
    union, count_at_threshold = detector.segment(rgb, "cat", threshold=threshold)
    np.testing.assert_array_equal(union, selected.max(axis=0, initial=0))
    assert count_at_threshold == len(selected)
    assert detector.segment(rgb, "cat")[1] == count


def test_split_encoder_reuses_one_frame(native, detector, rgb):
    tokenizer = os.environ.get("SAM3_TOKENIZER", MODEL_DIRS["decoder"] / "onnx/tokenizer.json")
    model = native.Detector(plan("decoder"), tokenizer, encoder=plan("encoder"))
    first, second, repeat = model.instances_many(rgb, ["cat", "dog", "cat"])
    assert first and not second and len(first) == len(repeat)
    for a, b in zip(first, repeat):
        assert a.bbox == b.bbox and a.score == pytest.approx(b.score)
        np.testing.assert_array_equal(a.mask, b.mask)
    expected, _ = detector.segment(rgb, "cat")
    actual, _ = model.segment(rgb, "cat")
    assert np.count_nonzero(actual & expected) > 0.98 * np.count_nonzero(actual | expected)
    assert model.labels(rgb, "cat").any()


def test_refinement_with_and_without_prior(native, detector, rgb):
    tracker = native.Tracker(plan("refine"), "refine")
    union, _ = detector.segment(rgb, "cat")
    y, x = np.argwhere(union)[np.count_nonzero(union) // 2]
    positive = (int(x), int(y), 1)
    plain = tracker.segment(rgb, [[positive]])
    refined = tracker.segment(rgb, [[positive, (1, 1, 0)]], prior=union)
    many = tracker.segment(rgb, [[positive] * 128], prior=union)
    for mask in (plain, refined, many):
        assert mask.shape == rgb.shape[:2] and mask.dtype == np.uint8
        assert np.isin(mask, [0, 255]).all()
    assert refined.any()
    np.testing.assert_array_equal(plain, tracker.segment(rgb, [[positive]]))


@pytest.mark.parametrize("mode", ["box", "points"])
def test_tracker_plan(native, mode, rgb):
    tracker = native.Tracker(plan(mode), mode)
    prompts = [[(250, 230, 1), (0, 0, 0)]] if mode == "points" else [(190, 170, 340, 320)]
    labels = tracker.segment(rgb, prompts)
    assert labels.shape == rgb.shape[:2] and labels.dtype == np.uint8
    assert labels.max() == 1


@pytest.mark.parametrize("actual,requested", [("points", "refine"), ("refine", "points")])
def test_wrong_tracker_plan(native, actual, requested):
    with pytest.raises(ValueError, match=requested):
        native.Tracker(plan(actual), requested)
