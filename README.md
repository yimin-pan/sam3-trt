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

**Text prompts** need a PCS plan and `tokenizer.json`. Use the JSON from `sam3-export pcs` or the matching checkpoint. Python and C++ tokenize prompts on the CPU at runtime. The TensorRT plan runs the text encoder on the GPU using the token IDs and attention mask.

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

`R` clears the result. `Q` quits. Text prompts support up to 30 tokens. Use `--help` for paths.

## Python API

```python
import cv2
from sam3_trt.pcs import Detector

rgb = cv2.cvtColor(cv2.imread("assets/example.png"), cv2.COLOR_BGR2RGB)
model = Detector("exports/sam3_pcs/trt/model.plan", "exports/sam3_pcs/onnx/tokenizer.json")
masks, scores = model.instances(rgb, "cat")
mask, count = model.segment(rgb, "dog")  # union of matching instances
```

## Benchmarks

Reference latency per image for two GPU pipelines, excluding file I/O. Tests used 4K images except for the RTX 5090 run on COCO val2017.

| Hardware | HF + PyTorch (ms) | TensorRT + CUDA (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Jetson Orin NX (zero-copy) | 6600 | 950 | 6.95× |
| Jetson Thor (MAXN, zero-copy) | 1709.8 | 125.9 | 13.58× |
| RTX 3090 | 438 | 75 | 5.82× |
| RTX 5090 (COCO val2017) | 120.9 | 24.8 | 4.88× |
| A10 | 545.3 | 161.1 | 3.38× |
| A100 (40 GB SXM4) | 314.1 | 48.8 | 6.43× |
| H100 (PCIe) | 265.3 | 34.6 | 7.66× |
| H100 (SXM5) | 213.2 | 24.9 | 8.56× |
| GH200 (no zero-copy) | 142.3 | 23.3 | 6.11× |
| GH200 (zero-copy) | 142.3 | 26.4 | 5.39× |
| B200 (SXM6) | 160.0 | 17.7 | 9.03× |

Run either demo with `--benchmark` to time all four modes on your GPU without opening a window.

## Acknowledgments

Based on [SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT) by dataplayer12.
