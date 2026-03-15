import os
import argparse
import torch
from transformers.models.sam3 import Sam3Processor, Sam3Model
from PIL import Image
import requests


class Sam3ONNXWrapper(torch.nn.Module):
    def __init__(self, sam3, input_ids, attention_mask):
        super().__init__()
        self.sam3 = sam3
        self.register_buffer("const_input_ids", input_ids.to(torch.int64).cpu())
        self.register_buffer(
            "const_attention_mask", attention_mask.to(torch.int64).cpu()
        )

    def forward(self, pixel_values):
        outputs = self.sam3(
            pixel_values=pixel_values,
            input_ids=self.const_input_ids,
            attention_mask=self.const_attention_mask,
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
        default="onnx_tensorrt/sam3.onnx",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)

    model = Sam3Model.from_pretrained("facebook/sam3").to(args.device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model.eval()

    image_url = "http://images.cocodataset.org/val2017/000000077595.jpg"
    image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")
    
    # save image in assets/example.png
    os.makedirs("assets", exist_ok=True)
    image.save("assets/example.png")
    
    inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(args.device)
    pixel_values = inputs["pixel_values"]
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    wrapper = Sam3ONNXWrapper(model, input_ids, attention_mask).to(args.device).eval()
    torch.onnx.export(
        wrapper,
        (pixel_values,),
        args.onnx_save_path,
        input_names=["pixel_values"],
        output_names=["pred_masks", "pred_logits", "presence_logits", "semantic_seg"],
        dynamo=False,
        opset_version=17,
    )
    print(f"Exported ONNX model to {args.onnx_save_path}")
