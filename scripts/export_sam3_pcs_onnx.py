import os

import cv2
import argparse
import numpy as np
import onnx
from onnx import helper, TensorProto
import torch
from transformers.models.sam3 import Sam3Processor, Sam3Model

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, input_ids, attention_mask):
        outputs = self.model(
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


def fix_conditional_squeeze_nodes(model_path: str, output_path: str) -> int:
    """Replace If(cond, then=Squeeze, else=Identity) patterns with plain Squeeze nodes.

    TensorRT requires both branches of an If node to produce the same output shape.
    PyTorch's .squeeze(-1) on a dimension that is always 1 at runtime emits this
    pattern, which TRT cannot handle.  Since the squeezed dimension is always 1 we
    can safely unconditionally apply the Squeeze.

    Returns the number of nodes replaced.
    """
    model = onnx.load(model_path, load_external_data=False)
    graph = model.graph

    nodes_to_remove = []
    nodes_to_insert = []  # list of (node,) tuples to append

    for node in graph.node:
        if node.op_type != "If":
            continue

        then_branch, else_branch = None, None
        for attr in node.attribute:
            if attr.name == "then_branch":
                then_branch = attr.g
            elif attr.name == "else_branch":
                else_branch = attr.g

        if then_branch is None or else_branch is None:
            continue

        then_ops = [n.op_type for n in then_branch.node]
        else_ops = [n.op_type for n in else_branch.node]

        # Only handle the Constant+Squeeze vs Identity pattern
        if then_ops != ["Constant", "Squeeze"] or else_ops != ["Identity"]:
            continue

        # Find the Squeeze node inside then_branch
        squeeze_node = next(n for n in then_branch.node if n.op_type == "Squeeze")

        # The first input of the Squeeze is the outer-scope tensor being squeezed
        outer_tensor = squeeze_node.input[0]

        # Decode the axis constant (raw_data is a packed int64; -1 → 0xffffffffffffffff)
        const_node = next(n for n in then_branch.node if n.op_type == "Constant")
        axes_array = onnx.numpy_helper.to_array(const_node.attribute[0].t)
        axes_list = axes_array.flatten().tolist()

        # Build a replacement Constant node for the axes (in the main graph)
        axes_const_name = node.name + "_squeeze_axes_const"
        axes_const = helper.make_node(
            "Constant",
            inputs=[],
            outputs=[axes_const_name],
            name=node.name + "_axes_const",
            value=helper.make_tensor(
                axes_const_name, TensorProto.INT64, [len(axes_list)], axes_list
            ),
        )

        # Build the replacement Squeeze node
        replacement = helper.make_node(
            "Squeeze",
            inputs=[outer_tensor, axes_const_name],
            outputs=list(node.output),
            name=node.name + "_squeeze_replacement",
        )

        nodes_to_remove.append(node)
        nodes_to_insert.append(axes_const)
        nodes_to_insert.append(replacement)

    for node in nodes_to_remove:
        graph.node.remove(node)
    for node in nodes_to_insert:
        graph.node.append(node)

    onnx.save(model, output_path)
    return len(nodes_to_remove)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="cat")
    parser.add_argument(
        "--onnx_save_path",
        type=str,
        default="exports/sam3_pcs/onnx/model.onnx",
    )
    parser.add_argument(
        "--prompt_save_dir",
        type=str,
        default="exports/sam3_pcs/prompts",
        help="Directory for .txt outputs (relative to repo root, or absolute).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Load model and processor
    model = Sam3Model.from_pretrained("facebook/sam3").to("cpu")
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model.eval()

    # Load image
    image_path = os.path.join(_PROJECT_ROOT, "assets", "example.png")
    image = cv2.imread(image_path)

    # Get model input from processor
    inputs = processor(images=image, text=args.prompt, return_tensors="pt").to("cpu")
    pixel_values = inputs["pixel_values"]
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Export ONNX Model
    os.makedirs(os.path.dirname(args.onnx_save_path) or ".", exist_ok=True)
    wrapper = OnnxWrapper(model).to("cpu").eval()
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

    # Fix If(Squeeze/Identity) nodes that TensorRT cannot handle due to shape mismatch
    n_fixed = fix_conditional_squeeze_nodes(args.onnx_save_path, args.onnx_save_path)
    if n_fixed:
        print(f"Fixed {n_fixed} conditional-squeeze If node(s) for TensorRT compatibility")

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
