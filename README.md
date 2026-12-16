# SAM 3 TRT

Segment images with text, boxes or points. The Python and C++ demos use the same TensorRT plans and controls.

## Setup

Run from the repository root. Use Python 3.10+ with either the [native extension](#native-python-and-c-api) or the reference runtime using CUDA-enabled PyTorch and TensorRT Python bindings. Plain `pip install .` skips runtime dependencies and model files.

**Already have a compatible plan?** For the reference Python demo, install the following dependencies.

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

## Reference Python API

```python
import cv2
from sam3_trt.pcs import Detector

rgb = cv2.cvtColor(cv2.imread("assets/example.png"), cv2.COLOR_BGR2RGB)
model = Detector("exports/sam3_pcs/trt/model.plan", "exports/sam3_pcs/onnx/tokenizer.json")
masks, scores = model.instances(rgb, "cat")
mask, count = model.segment(rgb, "dog")  # union of matching instances
```

## Native Python and C++ API

The optional pybind11 extension and C++ applications use the same `sam3_trt` shared library. The library now contains both detector and tracker kernels. Rebuild existing C++ clients and link against `sam3_trt`. The CMake target `sam3_tracker_trt` remains an alias for source builds.

To build the Python extension, install the CUDA Toolkit, TensorRT and OpenCV development libraries, CMake, a C++17 compiler and Python development headers. From this checkout, run the following on the deployment target. Select a CUDA architecture supported by the target toolkit and GPU.

```bash
# Example for RTX 5090. Use 87 for Jetson Orin.
CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=120" python -m pip install . ./bindings
```

The first package supplies the Python API and export tools. The second packages the extension and its matching shared library. The native path uses NumPy and the Python `tokenizers` package. It needs no PyTorch, TensorRT Python bindings or Rust toolchain for inference. Model export and plan building remain separate steps. Native dependencies including TensorRT and OpenCV must be discoverable by the system loader. The Python demo uses the native extension when installed.

```python
import cv2
from sam3_trt.native import Detector

rgb = cv2.cvtColor(cv2.imread("assets/example.png"), cv2.COLOR_BGR2RGB)
model = Detector(
    "exports/sam3_pcs/trt/model.plan",
    "exports/sam3_pcs/onnx/tokenizer.json",
    threshold=0.5,
    mask_threshold=0.5,
)
masks, scores = model.instances(rgb, "cat", threshold=0.6)
union, count = model.segment(rgb, "cat")
for box, crop, score in model.crops(rgb, "cat"):
    x, y, width, height = box
    print(box, crop.shape, score)
```

- `threshold` filters whole detections. The score is the sigmoid of the query logit multiplied by the sigmoid of the presence logit. A per-call threshold overrides the default for that request. The Python detector defaults to 0.5 and the existing C++ constructor defaults to 0.3. Pass the same values to compare them.
- `mask_threshold` binarizes each resized probability map. The scored APIs use strict greater-than comparisons for both thresholds. A retained query can have an empty foreground. Its crop has zero area and its score is preserved.
- `instances` returns independent, potentially overlapping full-image masks and a parallel array of scores in query order. `crops` keeps only the tight rectangle per instance. Coordinates are in original image pixels and masks are uint8 with values 0 and 255. Results own their memory across calls.
- `segment` returns the foreground union and accepted count. `labels` retains the demo's one-winner-per-pixel visualization. `semantic` uses the separate semantic head, which requires a plan built without `--instances-only`.

In C++, use `SAM3PCS::instances` for scored crops, `segment` for the union and count, and `instance_segmentation` for demo labels. Each `SAM3Instance` holds a `cv::Rect bbox`, a cropped `cv::Mat mask` and a `float score`. Supply RGB `CV_8UC3` data and a `SAM3Prompt` from the tokenizer. Serialize calls on each C++ object. The Python wrapper serializes a model's calls and releases the GIL during inference.

### One image, multiple prompts

For repeated prompts on a frame, export and compile a matched encoder and decoder from the same checkpoint. The decoder export writes the tokenizer.

```bash
for mode in encoder decoder; do
    sam3-export "$mode"
    sam3-build "$mode" --precision fp16
done
```

```python
from sam3_trt.native import Detector

model = Detector(
    "exports/sam3_decoder/trt/model.plan",
    "exports/sam3_decoder/onnx/tokenizer.json",
    encoder="exports/sam3_encoder/trt/model.plan",
)
cats, dogs = model.instances_many(rgb, ["cat", "dog"])
```

Each result is a list of scored crops. `instances_many` encodes the image once per call and runs the decoder once per prompt in request order. Features stay in GPU-accessible buffers. A regular PCS plan can use the same API, but runs its full network for each prompt. In C++ pass the decoder path, score threshold, mask threshold and encoder path to `SAM3PCS`, then call `instances_many` with a vector of prompts.

### Interactive mask refinement

```bash
sam3-export refine
sam3-build refine --precision fp16
```

```python
from sam3_trt.native import Tracker

prior, count = model.segment(rgb, "cat")
tracker = Tracker("exports/sam3_refine/trt/model.plan", "refine")
clicks = [(250, 230, 1), (10, 10, 0)]
mask = tracker.segment(rgb, [clicks], prior=prior if count else None)
```

The refinement plan accepts one object with 1–128 labeled clicks and an optional binary prior. It returns a 0/255 mask. The prior is resized to the prompt grid and mapped to logits from −8 to +8. The C++ equivalent is `SAM3TrackerPoints::interactive_segmentation(image, clicks, prior)` with a refinement plan and a mask threshold of 0.5. Regular `points` plans accept up to 32 objects with 32 clicks per object and return a label map. Regular `box` plans also return a label map. Click coordinates use the original image unless `prompt_size=(width, height)` is supplied.

### Testing

With the plans above at their default paths, the Python extension installed and the export and runtime dependencies available, run the GPU tests from this checkout. Install pytest and GoogleTest for the corresponding suites.

```bash
export SAM3_PLAN="$PWD/exports/sam3_pcs/trt/model.plan"
export SAM3_TOKENIZER="$PWD/exports/sam3_pcs/onnx/tokenizer.json"
export SAM3_REFINE_PLAN="$PWD/exports/sam3_refine/trt/model.plan"
python -m pytest -q tests
cmake -S . -B build -DSAM3_WITH_TOKENIZER=OFF -DSAM3_BUILD_TESTS=ON
cmake --build build --target test_runtime
ctest --test-dir build --output-on-failure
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
