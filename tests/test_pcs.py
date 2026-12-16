import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from sam3_trt.pcs import Detector, _instances, load_tokenizer
from sam3_trt.runtime import _preprocess


def test_prompt_switching_and_token_limit(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"<|startoftext|>": 0, "<|endoftext|>": 1, "cat": 2, "dog": 3}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|startoftext|> $A <|endoftext|>",
        special_tokens=[("<|startoftext|>", 0), ("<|endoftext|>", 1)],
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    encode = load_tokenizer(path)
    assert encode("cat").tolist() == [[0, 2] + [1] * 30, [1] * 3 + [0] * 29]
    assert encode("dog")[0, 1] == 3
    assert encode("cat")[0, 1] == 2
    assert encode("cat " * 30)[1].sum() == 32
    for invalid in ("   ", "cat " * 31):
        with pytest.raises(ValueError):
            encode(invalid)


def test_rgb_preprocessing():
    rgb = np.full((9, 5, 3), [255, 0, 0], np.uint8)
    tensor = _preprocess(rgb[:, ::-1], "cpu")
    assert tensor.is_contiguous() and tensor.shape == (1, 3, 1008, 1008)
    assert tensor[0, :, -1, -1].tolist() == [1, -1, -1]


def test_masks_and_union():
    outputs = {
        "pred_logits": torch.tensor([[2.0, 1.0, -1.0]]),
        "presence_logits": torch.tensor([[0.0]]),
        "pred_masks": torch.tensor([[[[2., -2.]], [[-2., 2.]], [[2., 2.]]]]),
    }
    detector = Detector.__new__(Detector)
    for threshold, count in ((0.3, 2), (0.4, 1), (0.5, 0)):
        masks, scores = _instances(outputs, (3, 6), threshold, 0.5)
        assert masks.shape == (count, 3, 6) and masks.dtype == np.uint8
        np.testing.assert_allclose(scores, [0.4403985, 0.3655293][:count], rtol=1e-5)
        detector.instances = lambda *_: (masks, scores)
        union, matches = detector.segment(None, "plate")
        assert matches == count
        assert union.shape == (3, 6) and np.count_nonzero(union) == 9 * count


@pytest.mark.skipif("SAM3_TOKENIZER" not in os.environ, reason="needs an exported SAM 3 tokenizer")
def test_processor_parity():
    """Compare runtime IDs and masks to the original image-plus-text processor."""
    from transformers import Sam3Processor

    processor = Sam3Processor.from_pretrained("facebook/sam3", local_files_only=True)
    path = Path(os.environ["SAM3_TOKENIZER"])
    encode = load_tokenizer(path)
    rgb = np.random.default_rng(0).integers(256, size=(417, 1069, 3), dtype=np.uint8)
    prompts = [
        "cat", "silver metal bracket", "M6 screw, blue!", "螺丝", "  CAFÉ  ",
        "cafe\u0301", "a\tblue car", "😸", "a <|endoftext|> b", "cat " * 30, "cat",
    ]
    expected = []
    for text in prompts:
        values = processor(images=rgb, text=text, return_tensors="pt")
        rows = torch.cat((values.input_ids, values.attention_mask))
        assert torch.equal(encode(text), rows), text
        expected.extend(rows.tolist())
    torch.testing.assert_close(_preprocess(rgb, "cpu"), values.pixel_values, atol=1e-6, rtol=0)
    if "SAM3_CPP_TOKENIZER" in os.environ:
        result = subprocess.run(
            [os.environ["SAM3_CPP_TOKENIZER"], path],
            input="\n".join([*prompts, "cat " * 31, "  "]) + "\n",
            text=True, capture_output=True, check=True,
        )
        lines = result.stdout.splitlines()
        assert lines[-2:] == ["invalid", "invalid"]
        assert [list(map(int, line.split())) for line in lines[:-2]] == expected


@pytest.mark.skipif(
    not {"SAM3_PLAN", "SAM3_TOKENIZER"} <= os.environ.keys(),
    reason="needs a local TensorRT PCS plan, tokenizer and GPU",
)
def test_live_prompt_switching():
    import cv2

    image = Path(__file__).resolve().parents[1] / "assets/example.png"
    rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
    detector = Detector(os.environ["SAM3_PLAN"], os.environ["SAM3_TOKENIZER"])
    cats, scores = detector.instances(rgb, "cat")
    dogs, _ = detector.instances(rgb, "dog")
    repeat, repeat_scores = detector.instances(rgb, "cat")
    assert len(cats) > 0 and len(dogs) == 0
    np.testing.assert_array_equal(cats, repeat)
    np.testing.assert_allclose(scores, repeat_scores, atol=1e-5)


def test_instance_labels_and_semantic_head():
    detector = Detector.__new__(Detector)
    detector.stream = None
    detector.threshold, detector.mask_threshold = 0.3, 0.5
    rgb = np.zeros((1, 3, 3), np.uint8)
    outputs = {
        "pred_logits": torch.tensor([[-5., 2., 2.]]),
        "presence_logits": torch.tensor([[2.]]),
        "pred_masks": torch.tensor([[[[1., 1., 1.]], [[1., 1., -1.]], [[-1., 1., -1.]]]]),
        "semantic_seg": torch.tensor([[[[-1., 1., 1.]]]]),
    }
    detector._predict = lambda *args: outputs
    detector.dtypes = dict.fromkeys(outputs)
    np.testing.assert_array_equal(detector.labels(rgb, "cat"), [[2, 2, 0]])
    np.testing.assert_array_equal(detector.semantic(rgb, "cat"), [[0, 255, 255]])
    outputs["presence_logits"].fill_(-5)
    assert not detector.labels(rgb, "dog").any()
    del detector.dtypes["semantic_seg"]
    with pytest.raises(ValueError, match="semantic_seg"):
        detector.semantic(rgb, "cat")
