import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from sam3_trt import export


@pytest.mark.parametrize(
    "mode,folder,prompts",
    [
        ("pcs", "sam3_pcs", {"input_ids": (1, 32), "attention_mask": (1, 32)}),
        ("box", "sam3_tracker_box", {"input_boxes": (1, 2, 4)}),
        ("points", "sam3_tracker_points", {"input_points": (1, 2, 2, 2), "input_labels": (1, 2, 2)}),
        ("refine", "sam3_refine", {
            "input_points": (1, 1, 2, 2), "input_labels": (1, 1, 2),
            "prior": (1, 1, 288, 288), "has_prior": (1,),
        }),
    ],
)
def test_export_contract(mode, folder, prompts, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    loaders = Mock()
    processor = Mock()
    processor.image_processor.size = {"height": 1008, "width": 1008}
    processor.return_value.input_ids = torch.ones(1, 32, dtype=torch.long)
    processor.return_value.attention_mask = torch.ones(1, 32, dtype=torch.long)
    loaders.load_detector_processor.return_value = processor
    loaders.load_tracker_processor.return_value = processor
    loaders.load_tracker.return_value.prompt_encoder.mask_input_size = (288, 288)
    monkeypatch.setitem(sys.modules, "sam3_trt.load_sam3", loaders)
    write = Mock()
    monkeypatch.setattr(torch.onnx, "export", write)

    path = export.export_onnx(mode)
    options = write.call_args.kwargs
    assert options["f"] == path == Path("exports", folder, "onnx/model.onnx")
    assert options["input_names"] == ["pixel_values", *prompts]
    assert {k: tuple(v.shape) for k, v in options["kwargs"].items()} == {
        "pixel_values": (1, 3, 1008, 1008), **prompts,
    }
    tokenizer = processor.tokenizer.backend_tokenizer
    if mode == "pcs":
        assert options["dynamic_shapes"] is None
        assert options["output_names"] == ["pred_masks", "pred_logits", "presence_logits", "semantic_seg"]
        tokenizer.no_padding.assert_called_once()
        tokenizer.no_truncation.assert_called_once()
        tokenizer.save.assert_called_once_with(str(path.with_name("tokenizer.json")))
    elif mode == "refine":
        loaders.load_tracker.assert_called_once_with(refine=True)
        assert options["output_names"] == ["pred_masks"]
        pixels, points, labels, prior, flag = options["dynamic_shapes"]
        assert pixels is prior is flag is None
        assert points == labels and set(points) == {2}
        assert options["kwargs"]["has_prior"].dtype == torch.bool
    else:
        assert options["output_names"] == ["pred_masks", "iou_scores"]
        axes = options["dynamic_shapes"]["inputs"]
        for name in prompts:
            assert set(axes[name]) == ({1} if mode == "box" else {1, 2})
        if mode == "points":
            assert axes["input_points"] == axes["input_labels"]
        tokenizer.save.assert_not_called()


def test_custom_output(monkeypatch, tmp_path):
    destination = tmp_path / "custom.onnx"
    run = Mock()
    monkeypatch.setattr(export, "export_onnx", run)
    monkeypatch.setattr(sys, "argv", ["sam3-export", "pcs", "--output", str(destination)])
    export.main()
    run.assert_called_once_with("pcs", destination)


def test_tracker_uses_its_own_neck(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from sam3_trt import load_sam3

    video, tracker = Mock(), Mock()
    video.state_dict.return_value = {
        "detector_model.vision_encoder.backbone.weight": 1,
        "detector_model.vision_encoder.neck.weight": 2,
        "tracker_neck.weight": 3,
        "tracker_model.prompt_encoder.weight": 4,
        "tracker_model.memory_encoder.weight": 5,
    }
    expected = {
        "vision_encoder.backbone.weight": 1,
        "vision_encoder.neck.weight": 3,
        "prompt_encoder.weight": 4,
    }
    tracker.state_dict.return_value = expected
    monkeypatch.setattr(load_sam3, "_load_video_model", lambda: video)
    monkeypatch.setattr(load_sam3, "Sam3TrackerModel", lambda config: tracker)
    load_sam3.load_tracker()
    tracker.load_state_dict.assert_called_once_with(expected)

    del video.state_dict.return_value["tracker_neck.weight"]
    with pytest.raises(KeyError, match="tracker_neck.weight"):
        load_sam3.load_tracker()


def test_refinement_fp16_stability(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxconverter_common")
    from onnx.reference import ReferenceEvaluator
    from transformers import Sam3TrackerMaskDecoderConfig

    from sam3_trt.build import _convert_fp16
    from sam3_trt.load_sam3 import _RefinementDecoder

    class SelectMask(_RefinementDecoder):
        def forward(self, masks, ious):
            return self._dynamic_multimask_via_stability(masks, ious)[0]

    # A full foreground has 82,944 pixels. Casting that count to FP16 would
    # turn the stability ratio into inf/inf and select the wrong alternative.
    masks = torch.full((2, 1, 4, 288, 288), -1.0)
    masks[0, :, 0] = 1
    masks[1, :, 0] = 0  # Unstable, so select the highest-IoU alternative.
    ious = torch.ones(2, 1, 4)
    source, half = tmp_path / "select.onnx", tmp_path / "half.onnx"
    head = SelectMask(Sam3TrackerMaskDecoderConfig()).eval()
    torch.onnx.export(head, (masks, ious), f=source, input_names=["masks", "ious"], dynamo=True)
    _convert_fp16(source, half)
    (selected,) = ReferenceEvaluator(str(half)).run(None, {"masks": masks.numpy(), "ious": ious.numpy()})
    assert (selected[0] == 1).all()
    assert (selected[1] == -1).all()
