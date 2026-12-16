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
