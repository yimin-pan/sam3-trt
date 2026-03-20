import os

import cv2
import argparse
import torch
from transformers.models.sam3 import Sam3Processor, Sam3Model

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))


class Sam3ONNXWrapper(torch.nn.Module):
    def __init__(self, sam3, input_ids, attention_mask):
        super().__init__()
        self.sam3 = sam3

    def forward(self, pixel_values, input_ids, attention_mask):
        outputs = self.sam3(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return (
            outputs.pred_masks,
            outputs.pred_logits,
            outputs.presence_logits,
            outputs.semantic_seg,
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--prompt", type=str, default="cat")
    parser.add_argument(
        "--onnx_save_path",
        type=str,
        default="sam3/onnx/sam3.onnx",
    )
    parser.add_argument(
        "--prompt_save_dir",
        type=str,
        default=os.path.join("sam3", "prompts"),
        help="Directory for .txt outputs (relative to repo root, or absolute).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Load model and processor
    model = Sam3Model.from_pretrained("facebook/sam3").to(args.device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model.eval()

    # Load image
    image_path = os.path.join(_PROJECT_ROOT, "assets", "example.png")
    image = cv2.imread(image_path)

    # Get model input from processor
    inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(
        args.device
    )
    pixel_values = inputs["pixel_values"]
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Export ONNX Model
    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)
    wrapper = Sam3ONNXWrapper(model, input_ids, attention_mask).to(args.device).eval()
    torch.onnx.export(
        wrapper,
        (pixel_values, input_ids, attention_mask),
        args.onnx_save_path,
        input_names=["pixel_values", "input_ids", "attention_mask"],
        output_names=["pred_masks", "pred_logits", "presence_logits", "semantic_seg"],
        dynamo=False,
        opset_version=17,
    )
    print(f"Exported ONNX model to {args.onnx_save_path}")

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
