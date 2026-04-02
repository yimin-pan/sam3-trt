import os
import sys

import cv2
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_sam3 import load_detector_processor

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="cat")
    parser.add_argument(
        "--prompt_save_dir",
        type=str,
        default="exports/sam3_pcs/prompts",
        help="Directory for .txt outputs (relative to repo root, or absolute).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Load processor
    processor = load_detector_processor()

    # Load image (repo root = parent of scripts/)
    image_path = os.path.join(_PROJECT_ROOT, "assets", "example.png")
    image = cv2.imread(image_path)

    # Get model input from processor
    inputs = processor(images=image, text=args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Save input_ids and attention_mask
    prompt_save_dir = os.path.join(_PROJECT_ROOT, args.prompt_save_dir)
    os.makedirs(prompt_save_dir, exist_ok=True)
    prompt_save_path = os.path.join(prompt_save_dir, args.prompt + ".txt")
    ids_row = input_ids[0].detach().cpu().tolist()
    mask_row = attention_mask[0].detach().cpu().tolist()
    with open(prompt_save_path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(x) for x in ids_row) + "\n")
        f.write(" ".join(str(x) for x in mask_row) + "\n")
    print(f"Saved token tensors to {prompt_save_path}")
