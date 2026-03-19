import os
import argparse
import torch
import numpy as np
from transformers.models.sam3 import Sam3Processor
from PIL import Image
import requests
import cv2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--prompt", type=str, default="cat")
    parser.add_argument(
        "--onnx_save_path",
        type=str,
        default="onnx_tensorrt/sam3.onnx",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)

    image_path = "assets/example.png"
    image = cv2.imread(image_path)

    text = args.prompt
    input_box_xyxy = [100, 150, 300, 300]
    input_boxes = [[input_box_xyxy]]  # [batch, num_boxes, 4]
    input_boxes_labels = [[1]]  # 1 = positive box

    processor = Sam3Processor.from_pretrained("facebook/sam3")
    inputs = processor(
        images=image,
        text=text,
        input_boxes=input_boxes,
        input_boxes_labels=input_boxes_labels,
        return_tensors="pt",
    ).to(args.device)

    for k, v in inputs.items():
        print(k)
        print(v.shape, v.dtype)

    print("-" * 100)

    print(inputs["input_boxes"][0, 0])
    image_h, image_w = image.shape[:2]
    print(input_box_xyxy[0] / image_w, input_box_xyxy[1] / image_h)
    print(input_box_xyxy[2] / image_w, input_box_xyxy[3] / image_h)

    print("-" * 100)
    print(inputs["input_ids"])
    print(inputs["attention_mask"])
