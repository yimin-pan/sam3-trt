# SAM 3 TRT

Segment images with text, boxes or clicks from Python or C++. In the [Jetson Orin NX benchmark](#benchmarks), TensorRT processed a 4K image in 0.95 seconds versus 6.6 seconds with PyTorch.

FP16 weights use half the memory of FP32 weights. The same runtime works on Jetson and desktop NVIDIA GPUs without requiring PyTorch for inference.

## Install

Use Python 3.10+ and a C++17 compiler. On Linux x86-64, use a CUDA 13 compatible NVIDIA driver. Pip installs CUDA and TensorRT 11.5, and CMake builds OpenCV. On Jetson, use the JetPack development packages.

**Already have a compatible plan?** Run `python -m pip install .` for the Python API or `python -m pip install ".[demo]"` for the [Python demo](#python).

To build your first plan, request access to [facebook/sam3](https://huggingface.co/facebook/sam3), then run these commands on the machine where you'll use it.

```bash
export HF_TOKEN="hf_your_token_here"
python -m pip install ".[export,demo]"
python sam3_trt/build.py pcs
```

The script exports ONNX once and builds an **FP16** plan. Use `pcs` for text, `box` for boxes or `points` for clicks. Only text needs `tokenizer.json`.

<details>
<summary>Build requirements, GPU selection and Jetson</summary>

Run pip from the repository root with Python development headers available. The first Linux x86-64 install downloads several GB. Pip keeps the CUDA compiler in its temporary build environment. On Jetson, use JetPack’s `cv2` for the demo and its TensorRT Python bindings to build plans.

The build detects your GPU. To override it, set `CUDAARCHS` to the [NVIDIA compute capability](https://developer.nvidia.com/cuda/gpus) without the decimal point, e.g. `export CUDAARCHS=87` for Jetson Orin.

To keep PyTorch off Jetson, run `python sam3_trt/export.py pcs` on a workstation and copy `exports/sam3_pcs/onnx/` to the same path on Jetson. There, run `python -m pip install .` and then `python sam3_trt/build.py pcs`. For FP16 on TensorRT 11+, add `onnx "onnxconverter-common>=1.16"` to the install command.

For tools only, add `-Cwheel.cmake=false` to the pip command to skip the C++ extension. ONNX export works on CPU without TensorRT.

</details>

<details>
<summary>Install directly from Git</summary>

```bash
python -m pip install "sam3-tensorrt @ git+https://github.com/yimin-pan/sam3-trt.git@feat/unified-tensorrt-runtime"
```

To build plans, use `sam3-tensorrt[export]` in the command above and run `python -m sam3_trt.build pcs`.

</details>

## Run the demos

### Python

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

The [Python tests](tests/test_native.py) show scored crops, multiple prompts and mask refinement. Run `python -m pytest -q -rs tests` to check your setup.

### C++

On Linux x86-64, run `python -m pip install --group cpp` (pip 25.1+) to install CUDA and TensorRT for CMake. Keep that environment for the runtime libraries. Jetson uses JetPack directly.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSAM3_BUILD_DEMO=ON
cmake --build build -j
./build/sam3_demo "cat"
```

CMake finds or builds OpenCV. The Linux demo needs GTK or Qt5. Text mode uses Git and Rust/Cargo. For trackers alone, add `-DSAM3_WITH_TOKENIZER=OFF`.

For a library-only build, omit `-DSAM3_BUILD_DEMO=ON` and add `-DSAM3_WITH_TOKENIZER=ON` if you need text prompts. Pass RGB bytes as `SAM3RGBView{data, width, height, stride_bytes}`. Returned `SAM3Mask` objects own their pixels.

### Controls

| Key | Mode | Controls |
| --- | --- | --- |
| `1` / `2` | Instances / semantic mask | `T` to type a prompt, Enter to apply |
| `3` | Boxes | Drag a box, then Enter to add it |
| `4` | Points | Click to include, Shift-click to exclude, Enter for the next object |

`R` clears the result. `Q` quits. Text prompts support up to 30 tokens. Use `--help` for custom paths.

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

Build `pcs`, `box` and `points`, then run either demo with `--benchmark` to time all four modes.

## Acknowledgments

Based on [SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT) by dataplayer12.
