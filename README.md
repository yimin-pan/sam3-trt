# SAM 3 TRT

Segment images with text, boxes or clicks. Python calls the same C++ TensorRT runtime through pybind11, including CUDA preprocessing and mask generation.

## Build a plan

Already have a compatible plan? [Run the demos](#run-the-demos). Otherwise, request access to [facebook/sam3](https://huggingface.co/facebook/sam3), set `HF_TOKEN` and run from the repository root.

```bash
python -m pip install ".[export]"
sam3-export pcs
sam3-build pcs
```

Both commands run Python. `sam3-export` uses PyTorch to write FP32 ONNX. `sam3-build` uses the TensorRT Python bindings on the target GPU to build an **FP16 plan by default**. Use `--precision fp32` to opt into FP32.

If you export elsewhere, copy the entire `exports/sam3_pcs/onnx/` directory to the target and run `python -m pip install ".[fp16]"` there before building.

Text prompts use `model.plan` and `tokenizer.json`. Both demos tokenize on the CPU at runtime. For boxes or clicks, replace `pcs` with `box` or `points` in both commands. These plans need no tokenizer.

## Run the demos

Both builds need a C++17 compiler, CMake 3.19+, the CUDA Toolkit and development libraries for TensorRT and OpenCV. Set `arch` for your GPU.

```bash
arch=87  # Jetson Orin. Use 120 for RTX 5090.
```

### Python

Use Python 3.10+ with development headers. For the demo, use Jetson's system `cv2` or run `python -m pip install opencv-python`.

```bash
CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=$arch" python -m pip install . ./bindings
python examples/demo.py "cat"
```

The first package provides the Python API and tools. The second builds the required C++ extension. Inference takes RGB NumPy arrays and runs without PyTorch or the TensorRT Python bindings.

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
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$arch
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

See the [runtime guide](docs/runtime.md) for scored crops, multiple prompts per image and mask refinement, or [testing](docs/testing.md) for CPU and GPU checks.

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
