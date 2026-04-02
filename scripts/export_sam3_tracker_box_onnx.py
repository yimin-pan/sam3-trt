import argparse
import os
import sys

import cv2
import torch
from torch.export import Dim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_sam3 import load_tracker, load_tracker_processor

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, input_boxes):
        outputs = self.model(
            pixel_values=pixel_values,
            input_boxes=input_boxes,
            input_points=None,
            input_labels=None,
        )
        return outputs.pred_masks, outputs.iou_scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--onnx_save_path",
        type=str,
        default="exports/sam3_tracker_box/onnx/model.onnx",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    processor = load_tracker_processor()
    model = load_tracker().to("cpu")
    model.eval()

    image_path = os.path.join(_PROJECT_ROOT, "assets", "example.png")
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"failed to read image: {image_path}")

    input_boxes = [[[82, 69, 548, 415], [90, 90, 200, 200]]]
    inputs = processor(
        images=image,
        input_boxes=input_boxes,
        return_tensors="pt",
    ).to("cpu")
    pixel_values = inputs["pixel_values"]
    input_boxes = inputs["input_boxes"]

    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)
    wrapper = OnnxWrapper(model).to("cpu").eval()
    boxes_n = Dim("boxes_n", min=1, max=32)
    torch.onnx.export(
        wrapper,
        (pixel_values, input_boxes),
        args.onnx_save_path,
        input_names=["pixel_values", "input_boxes"],
        output_names=["pred_masks", "iou_scores"],
        dynamo=True,
        dynamic_shapes={
            "pixel_values": None,
            "input_boxes": {1: boxes_n},
        },
    )
    print(f"Exported box-only ONNX model to {args.onnx_save_path}")
