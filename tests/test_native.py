"""Optional GPU integration tests for the same shared library used by C++."""

import os
from pathlib import Path

import numpy as np
import pytest

from sam3_trt import MODEL_DIRS, Detector, Tracker


def plan(mode):
    name = "SAM3_PLAN" if mode == "pcs" else f"SAM3_{mode.upper()}_PLAN"
    path = Path(os.environ.get(name, MODEL_DIRS[mode] / "trt/model.plan"))
    if name not in os.environ and not path.is_file():
        pytest.skip(f"Set {name} or build {mode}")
    return path


@pytest.fixture(scope="module", autouse=True)
def require_bindings():
    pytest.importorskip("_sam3_trt", exc_type=ModuleNotFoundError)


@pytest.fixture(scope="module")
def rgb():
    cv2 = pytest.importorskip("cv2", reason="OpenCV is needed to read the demo image")

    path = Path(__file__).resolve().parents[1] / "assets/example.png"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="module")
def detector():
    tokenizer = os.environ.get("SAM3_TOKENIZER", MODEL_DIRS["pcs"] / "onnx/tokenizer.json")
    return Detector(plan("pcs"), tokenizer)


def test_live_prompt_switching(detector, rgb):
    cats, scores = detector.instances(rgb, "cat")
    dogs, _ = detector.instances(rgb, "dog")
    repeat, repeat_scores = detector.instances(rgb, "cat")
    assert len(cats) > 0 and len(dogs) == 0
    np.testing.assert_array_equal(cats, repeat)
    np.testing.assert_allclose(scores, repeat_scores, atol=1e-5)


def test_semantic_head(detector, rgb):
    try:
        mask = detector.semantic(rgb, "cat")
    except RuntimeError as error:
        if "no semantic_seg output" in str(error):
            pytest.skip("This plan was built with --instances-only")
        raise
    assert mask.shape == rgb.shape[:2] and mask.dtype == np.uint8
    assert np.isin(mask, [0, 255]).all() and mask.any()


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


def test_split_encoder_reuses_one_frame(detector, rgb):
    tokenizer = os.environ.get("SAM3_TOKENIZER", MODEL_DIRS["decoder"] / "onnx/tokenizer.json")
    model = Detector(plan("decoder"), tokenizer, encoder=plan("encoder"))
    first, second, repeat = model.instances_many(rgb, ["cat", "dog", "cat"])
    assert first and not second and len(first) == len(repeat)
    for a, b in zip(first, repeat):
        assert a.bbox == b.bbox and a.score == pytest.approx(b.score)
        np.testing.assert_array_equal(a.mask, b.mask)
    expected, _ = detector.segment(rgb, "cat")
    actual, _ = model.segment(rgb, "cat")
    assert np.count_nonzero(actual & expected) > 0.98 * np.count_nonzero(actual | expected)
    assert model.labels(rgb, "cat").any()


def test_refinement_with_and_without_prior(detector, rgb):
    tracker = Tracker(plan("refine"), "refine")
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
def test_tracker_plan(mode, rgb):
    tracker = Tracker(plan(mode), mode)
    prompts = [[(250, 230, 1), (0, 0, 0)]] if mode == "points" else [(190, 170, 340, 320)]
    labels = tracker.segment(rgb, prompts)
    assert labels.shape == rgb.shape[:2] and labels.dtype == np.uint8
    assert labels.max() == 1

    # Change the dynamic dimensions, then repeat with preview coordinates.
    if mode == "points":
        group = prompts + [[(493, 205, 1), (410, 241, 0), (0, 0, 0)]]
        preview = [[(500, 460, 1), (0, 0, 0)]]
    else:
        group = prompts + [(335, 179, 454, 313)]
        preview = [(380, 340, 680, 640)]
    multiple = tracker.segment(rgb, group)
    assert multiple.shape == labels.shape and np.isin(multiple, [0, 1, 2]).all()
    height, width = rgb.shape[:2]
    repeat = tracker.segment(rgb, preview, prompt_size=(width * 2, height * 2))
    np.testing.assert_array_equal(labels, repeat)


@pytest.mark.parametrize("actual,requested", [("points", "refine"), ("refine", "points")])
def test_wrong_tracker_plan(actual, requested):
    with pytest.raises(ValueError, match=requested):
        Tracker(plan(actual), requested)
