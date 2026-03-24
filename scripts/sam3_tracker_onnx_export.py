import os

import cv2
import argparse
import torch
from torch.export import Dim
from transformers import Sam3TrackerProcessor, Sam3TrackerModel

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, input_boxes, input_points, input_labels):
        outputs = self.model(
            pixel_values=pixel_values,
            input_boxes=input_boxes,
            input_points=input_points,
            input_labels=input_labels,
        )
        # keep only the highest iou mask for each object
        masks = outputs.pred_masks[:, :, 0]
        return masks


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--onnx_save_path",
        type=str,
        default="exports/sam3_tracker/onnx/model.onnx",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Load model and processor
    processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
    model = Sam3TrackerModel.from_pretrained("facebook/sam3").to("cpu")
    model.eval()

    # Load image
    image_path = os.path.join(_PROJECT_ROOT, "assets", "example.png")
    image = cv2.imread(image_path)

    # Example input tensors for tracing
    input_boxes = [
        [
            [82, 69, 548, 415],
            [90, 90, 200, 200],
        ]
    ]
    input_points = [
        [
            [[250, 230], [260, 240]],
            [[120, 120], [130, 130]],
        ]
    ]
    input_labels = [
        [
            [1, 1],
            [1, 1],
        ]
    ]
    inputs = processor(
        images=image,
        input_boxes=input_boxes,
        input_points=input_points,
        input_labels=input_labels,
        return_tensors="pt",
    ).to("cpu")
    pixel_values = inputs["pixel_values"]
    input_boxes = inputs["input_boxes"]
    input_points = inputs["input_points"]
    input_labels = inputs["input_labels"]

    # Export ONNX Model
    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)
    wrapper = OnnxWrapper(model).to("cpu").eval()
    N = Dim("N", min=0, max=32)
    M = Dim("M", min=0, max=32)
    torch.onnx.export(
        wrapper,
        (pixel_values, input_boxes, input_points, input_labels),
        args.onnx_save_path,
        input_names=["pixel_values", "input_boxes", "input_points", "input_labels"],
        output_names=["pred_masks"],
        dynamo=True,
        dynamic_shapes={
            "pixel_values": None,
            "input_boxes": {
                1: N,
            },
            "input_points": {1: N, 2: M},
            "input_labels": {1: N, 2: M},
        },
    )
    print(f"Exported ONNX model to {args.onnx_save_path}")
