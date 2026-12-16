# SAM 3 TRT

Segment images with text, boxes or clicks. Python and C++ share one TensorRT runtime through pybind11.

## Install

Pip fetches the source with Git and compiles the C++ extension. You need Python 3.10+ with development headers, a C++17 compiler, CMake 3.19+, the CUDA Toolkit and development libraries for TensorRT and OpenCV.

```bash
python -m pip install "git+https://github.com/yimin-pan/sam3-trt.git@feat/unified-tensorrt-runtime"
```

From a checkout, use `python -m pip install .` instead. Inference needs no PyTorch or TensorRT Python bindings.

## Build a plan

Already have a compatible plan? [Run the demos](#run-the-demos). Otherwise, request access to [facebook/sam3](https://huggingface.co/facebook/sam3), set `HF_TOKEN` and install the [TensorRT Python package](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html) on the target GPU machine. Run these commands from the repository root.

```bash
python -m pip install ".[export]"
sam3-build pcs
```

`sam3-build` exports FP32 ONNX on the first run and reuses it on later builds. Plans default to **FP16**. For boxes or clicks, replace `pcs` with `box` or `points`. Only text prompts need `tokenizer.json`.

See [building plans](docs/runtime.md#building-plans) for a tools-only install, separate export on a workstation and the Python API.

## Run the demos

Run these examples from the repository root.

### Python

Use Jetson’s system `cv2` or install `opencv-python`.

```bash
python examples/demo.py "cat"
```

```python
import cv2
from sam3_trt import Detector

rgb = cv2.cvtColor(cv2.imread("assets/example.png"), cv2.COLOR_BGR2RGB)
model = Detector("exports/sam3_pcs/trt/model.plan", "exports/sam3_pcs/onnx/tokenizer.json")
masks, scores = model.instances(rgb, "cat")
mask, count = model.segment(rgb, "basket")
```

For headless use, add `--output mask.png` or enter prompts with `--interactive`.

### C++

Text mode uses Git and Rust/Cargo to build the tokenizer. For trackers alone, add `-DSAM3_WITH_TOKENIZER=OFF`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/sam3_demo "cat"
```

### Controls

| Key | Mode | Controls |
| --- | --- | --- |
| `1` / `2` | Instances / semantic mask | `T` to type a prompt, Enter to apply |
| `3` | Boxes | Drag a box, then Enter to add it |
| `4` | Points | Click to include, Shift-click to exclude, Enter for the next object |

`R` clears the result. `Q` quits. Prompts support up to 30 tokens. Use `--help` for custom paths.

See the [runtime guide](docs/runtime.md) for scored crops, multiple prompts per image and refinement, or [testing](docs/testing.md) for CPU and GPU checks.

## CUDA architecture

CMake detects visible GPUs when building from source, including through pip. With no GPU visible, it prefers `120` (RTX 5090) when the toolkit supports it. Override with `CUDAARCHS=87 python -m pip install .` or `-DCMAKE_CUDA_ARCHITECTURES=87` for CMake.

| GPU | CUDA arch |
| --- | ---: |
| RTX 5090 / 5080 | 120 |
| Jetson Thor T5000 / T4000 | 110 |
| RTX 4090 / 4080 | 89 |
| Jetson AGX Orin / Orin NX / Orin Nano | 87 |
| RTX 3090 / 3080 | 86 |

For other GPUs, look up [NVIDIA compute capability](https://developer.nvidia.com/cuda/gpus) and remove the decimal point.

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
