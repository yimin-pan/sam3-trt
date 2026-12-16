"""Export SAM 3 to ONNX for the TensorRT builder."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and __spec__ is None:
    # Use the checkout when this file is run directly.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3_trt import MODEL_DIRS


def export_onnx(mode, output=None):
    """Write a detector or tracker graph and return its path."""
    if mode not in MODEL_DIRS:
        raise ValueError(f"Unknown SAM 3 export mode: {mode}")
    path = Path(output) if output is not None else MODEL_DIRS[mode] / "onnx/model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from torch.export import Dim

    from sam3_trt.load_sam3 import (
        load_detector,
        load_detector_processor,
        load_tracker,
        load_tracker_processor,
    )

    from sam3_trt.graphs import ImageEncoder, PromptDecoder, Refinement

    processor = (
        load_detector_processor()
        if mode in ("pcs", "encoder", "decoder")
        else load_tracker_processor()
    )
    size = processor.image_processor.size
    inputs = {"pixel_values": torch.zeros(1, 3, size["height"], size["width"])}
    dynamic_shapes = None
    features = ["feature0", "feature1", "feature2", "position"]
    if mode == "encoder":
        model = ImageEncoder(load_detector())
        output_names = features
    elif mode == "refine":
        tracker = load_tracker(refine=True)
        model = Refinement(tracker)
        inputs.update(
            input_points=torch.ones(1, 1, 2, 2),
            input_labels=torch.ones(1, 1, 2, dtype=torch.long),
            prior=torch.zeros(1, 1, *tracker.prompt_encoder.mask_input_size),
            has_prior=torch.zeros(1, dtype=torch.bool),
        )
        clicks = Dim("clicks", min=1, max=128)
        dynamic_shapes = (None, {2: clicks}, {2: clicks}, None, None)
        output_names = ["pred_masks"]
    elif mode in ("pcs", "decoder"):
        model = load_detector()
        if mode == "decoder":
            sizes = model.config.vision_config.backbone_feature_sizes
            channels = model.config.vision_config.fpn_hidden_size
            inputs = {
                key: torch.zeros(1, channels, *size)
                for key, size in zip(features, [*sizes, sizes[-1]])
            }
            model = PromptDecoder(model)
        text = processor(text="object", return_tensors="pt")
        inputs.update(input_ids=text.input_ids, attention_mask=text.attention_mask)
        output_names = ["pred_masks", "pred_logits", "presence_logits", "semantic_seg"]
    else:
        model = load_tracker()
        output_names = ["pred_masks", "iou_scores"]
        # Trace two objects so the exporter keeps the object count dynamic.
        if mode == "box":
            inputs["input_boxes"] = torch.tensor([[[82., 69., 548., 415.], [90., 90., 200., 200.]]])
            axes = {"input_boxes": {1: Dim("boxes_n", min=1, max=32)}}
        else:
            inputs["input_points"] = torch.ones(1, 2, 2, 2)
            inputs["input_labels"] = torch.ones(1, 2, 2, dtype=torch.long)
            points = {1: Dim("points_n", min=1, max=32), 2: Dim("points_m", min=1, max=32)}
            axes = {"input_points": points, "input_labels": points}
        dynamic_shapes = {"inputs": {"pixel_values": None, **axes}}

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, **inputs):
            outputs = self.model(**inputs)
            return tuple(getattr(outputs, name) for name in output_names)

    torch.onnx.export(
        (model if mode in ("encoder", "decoder", "refine") else Wrapper()).eval(),
        kwargs=inputs,
        f=path,
        input_names=list(inputs),
        output_names=output_names,
        dynamic_shapes=dynamic_shapes,
        dynamo=True,
    )
    if mode in ("pcs", "decoder"):
        # The processor pads the trace input. Leave padding to each runtime.
        tokenizer = processor.tokenizer.backend_tokenizer
        tokenizer.no_padding()
        tokenizer.no_truncation()
        tokenizer.save(str(path.with_name("tokenizer.json")))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODEL_DIRS)
    parser.add_argument("--output", type=Path, help="Output ONNX file (default: exports/<model>/onnx/model.onnx)")
    args = parser.parse_args(argv)
    print(f"Exported {export_onnx(args.mode, args.output)}")


if __name__ == "__main__":
    main()
