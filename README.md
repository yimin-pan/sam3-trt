# SAM 3 TRT

Segment images with text, boxes or points. The Python and C++ demos use the same TensorRT plans and controls.

## Setup

Run from the repository root. Python inference requires Python 3.10+, CUDA-enabled PyTorch and the TensorRT Python bindings. Plain `pip install .` skips runtime dependencies and model files.

**Already have a compatible plan?** Install the Python demo dependencies.

```bash
python -m pip install ".[runtime]" opencv-python
```

**Starting from scratch?** Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and set `HF_TOKEN` for export.

```bash
python -m pip install ".[export,fp16,runtime]"
sam3-export pcs
sam3-build pcs --precision fp16
```

Run `sam3-build` on the target GPU. If you export elsewhere, copy the whole `exports/sam3_pcs/onnx/` directory first.

**Text prompts** need `model.plan` and `tokenizer.json`. Use the JSON saved by `sam3-export pcs` or the copy from the checkpoint. Python’s `tokenizers` library encodes each prompt on the CPU at runtime. TensorRT receives token IDs and an attention mask. No separate tokenizer engine or prompt files are needed.

**Boxes and points** each need only their own plan. Replace `pcs` with `box` or `points` in both commands.

## Python demo

```bash
python examples/demo.py "cat"
```

For custom paths, add `--plan=model.plan --tokenizer=tokenizer.json`. For headless use, save a mask with `--output mask.png` or enter prompts with `--interactive`.

## C++ demo

Install the CUDA Toolkit, TensorRT and OpenCV development libraries, CMake 3.19+, Git and Rust/Cargo. Rust builds the [tokenizer](https://github.com/mlc-ai/tokenizers-cpp). Inference runs without Python.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
./build/sam3_demo "cat"
```

On Jetson Orin, add `-DCMAKE_CUDA_ARCHITECTURES=87`. For tracker modes alone, add `-DSAM3_WITH_TOKENIZER=OFF` to skip Rust.

## Shared controls

| Key | Mode | Controls |
| --- | --- | --- |
| `1` / `2` | Instances / semantic mask | `T` to type an ASCII prompt, Enter to apply |
| `3` | Boxes | Drag a box, then Enter to add it |
| `4` | Points | Click to include, Shift-click to exclude, Enter for the next object |

`R` clears the result. `Q` quits. Text prompts support up to 30 tokens. Use `--help` for paths or `--benchmark` to time all modes without a window.

## Python API

```python
import cv2
from sam3_trt.pcs import Detector

rgb = cv2.cvtColor(cv2.imread("assets/example.png"), cv2.COLOR_BGR2RGB)
model = Detector("exports/sam3_pcs/trt/model.plan", "exports/sam3_pcs/onnx/tokenizer.json")
masks, scores = model.instances(rgb, "cat")
mask, count = model.segment(rgb, "dog")  # union of matching instances
```

## Acknowledgments

Based on [SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT) by dataplayer12.
