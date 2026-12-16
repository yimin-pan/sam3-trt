"""Shared TensorRT execution for the batch-one detector and trackers."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate


def _preprocess(rgb, device):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ValueError("Expected a nonempty HWC RGB uint8 array")
    image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
    # Match the processor's uint8 bilinear resize before normalization.
    pixels = interpolate(image, (1008, 1008), mode="bilinear", align_corners=False, antialias=True)
    return pixels.to(device).float().div_(127.5).sub_(1).contiguous()


def _label_map(logits, size, threshold, ids=None):
    """The first qualifying object wins overlaps, just like the CUDA kernels."""
    labels = torch.zeros(size, dtype=torch.uint8, device=logits.device)
    if ids is None:
        ids = torch.arange(1, len(logits) + 1, dtype=torch.uint8, device=logits.device)
    # Bound the number of full-resolution masks in memory on large images.
    for start in range(0, len(logits), 8):
        batch = logits[None, start:start + 8]
        masks = interpolate(batch, size, mode="bilinear", align_corners=False)[0]
        active, first = (masks.sigmoid_() >= threshold).max(dim=0)
        labels = torch.where(active & (labels == 0), ids[start:][first], labels)
    return labels.cpu().numpy()


class Engine:
    """One context and stream. Reuse bindings while input shapes stay the same."""

    def __init__(self, plan, shapes):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(plan).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize {plan} on this GPU and TensorRT version")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot create TensorRT execution context")
        self.stream = torch.cuda.Stream()
        self.buffers = {}
        self.dtypes = {}
        self.dynamic = set()
        expected = {"pixel_values": (1, 3, 1008, 1008), **shapes}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if shape != expected.pop(name, None):
                raise ValueError(f"Unexpected tensor {name} {shape} in {plan}")
            if -1 in shape:
                self.dynamic.add(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            self.dtypes[name] = torch.from_numpy(np.empty((), dtype)).dtype
        expected.pop("semantic_seg", None)  # Optional for instances-only plans.
        if expected:
            raise ValueError(f"Missing tensors in {plan}: {', '.join(sorted(expected))}")

    def _run(self, rgb, **prompts):
        # Resolve all dynamic inputs before querying either tracker's output sizes.
        for name, value in prompts.items():
            if name in self.dynamic and not self.context.set_input_shape(name, tuple(value.shape)):
                raise ValueError(f"Plan rejected {name} shape {tuple(value.shape)}")
        for name, dtype in self.dtypes.items():
            if name in self.buffers and name not in self.dynamic:
                continue
            shape = tuple(self.context.get_tensor_shape(name))
            if name in self.buffers and self.buffers[name].shape == shape:
                continue
            if -1 in shape:
                raise RuntimeError(f"Unresolved TensorRT shape for {name}: {shape}")
            buf = torch.empty(shape, device=self.stream.device, dtype=dtype)
            if not self.context.set_tensor_address(name, buf.data_ptr()):
                raise RuntimeError(f"Cannot bind {name}")
            self.buffers[name] = buf

        self.buffers["pixel_values"].copy_(_preprocess(rgb, self.stream.device))
        for name, value in prompts.items():
            self.buffers[name].copy_(value)
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.buffers
