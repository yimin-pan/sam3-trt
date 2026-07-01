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

    def forward(self, pixel_values, input_points, input_labels):
        outputs = self.model(
            pixel_values=pixel_values,
            input_boxes=None,
            input_points=input_points,
            input_labels=input_labels,
        )
        return outputs.pred_masks, outputs.iou_scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--onnx_save_path",
        type=str,
        default="exports/sam3_tracker_points/onnx/model.onnx",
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

    input_points = [[[[250, 230], [260, 240]], [[120, 120], [130, 130]]]]
    input_labels = [[[1, 1], [1, 1]]]
    inputs = processor(
        images=image,
        input_points=input_points,
        input_labels=input_labels,
        return_tensors="pt",
    ).to("cpu")
    pixel_values = inputs["pixel_values"]
    input_points = inputs["input_points"]
    input_labels = inputs["input_labels"]

    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)
    wrapper = OnnxWrapper(model).to("cpu").eval()
    points_n = Dim("points_n", min=1, max=32)
    points_m = Dim("points_m", min=1, max=32)
    torch.onnx.export(
        wrapper,
        (pixel_values, input_points, input_labels),
        args.onnx_save_path,
        input_names=["pixel_values", "input_points", "input_labels"],
        output_names=["pred_masks", "iou_scores"],
        dynamo=True,
        dynamic_shapes={
            "pixel_values": None,
            "input_points": {1: points_n, 2: points_m},
            "input_labels": {1: points_n, 2: points_m},
        },
    )
    print(f"Exported points-only ONNX model to {args.onnx_save_path}")
