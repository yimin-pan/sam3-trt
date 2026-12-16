# Using SAM 3 TRT

Start with the [installation and demo](../README.md#run-the-demos). The examples below reuse the RGB image and detector from the [Python example](../README.md#python).

**Upgrading tracker plans** — Re-export and rebuild `box`, `points` and `refine` plans made before the tracker weight fix. The corrected exports use the tracker's own feature pyramid. Existing PCS plans are unaffected.

## Building plans

`sam3-build pcs` exports the checkpoint if needed, then builds a plan for the GPU running the command. It saves the original ONNX model, weights and tokenizer under `exports/sam3_pcs/onnx/` and the plan at `exports/sam3_pcs/trt/model.plan`. Run `sam3-export pcs` explicitly to refresh an existing export. To build from a custom file, use `sam3-build path/to/model.onnx path/to/model.plan`.

You can also build a plan directly from Python.

```python
from sam3_trt.build import build_model

plan_path = build_model("pcs")
```

Plans default to FP16. Use `--precision fp32` or `precision="fp32"` for FP32. Choosing a CUDA architecture at installation controls the compiled kernels. It does not change the GPU TensorRT targets when building a plan.

### Tools only

Use a separate Python environment to skip compiling the C++ extension. ONNX export can run on a CPU. Plan generation needs the target NVIDIA GPU and a compatible driver. On supported systems, [NVIDIA’s full TensorRT wheels](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html) provide the builder and runtime libraries without a separate CUDA Toolkit installation.

This example uses CUDA 13. For CUDA 12, use `tensorrt-cu12`. If TensorRT is already installed, skip the first line. On Jetson, match the TensorRT version to your JetPack installation.

```bash
python -m pip install tensorrt-cu13
python -m pip install -Cwheel.cmake=false ".[export]"
sam3-build pcs
```

The TensorRT wheels omit the C++ headers required to build the inference extension.

### Export on a workstation and build on Jetson

1. On the workstation, run `python -m pip install -Cwheel.cmake=false ".[export]"` and `sam3-export pcs`. This step needs no TensorRT.
2. Copy the entire `exports/sam3_pcs/onnx/` directory to the same relative path on Jetson.
3. On Jetson, check that Python can import TensorRT. Run `python -m pip install ".[fp16]"` from the checkout, then `sam3-build pcs`. This builds the Python extension and reuses the ONNX export without PyTorch. For plan generation alone, add `-Cwheel.cmake=false` to the pip command.

### Installing from Git

To include export dependencies in a Git install, use the package name with the URL. Add `-Cwheel.cmake=false` after `install` for tools only.

```bash
python -m pip install "sam3-tensorrt[export] @ git+https://github.com/yimin-pan/sam3-trt.git@feat/unified-tensorrt-runtime"
```

On Windows, set `OpenCV_DIR` to the folder containing `OpenCVConfig.cmake` and `TENSORRT_ROOT` to the TensorRT SDK folder before installing the extension. Make the SDK DLL directories available to Python when importing the package.

Pip compiles the extension when it builds a wheel from source. Installing a prebuilt or cached wheel skips GPU detection. To rebuild for another GPU or replace a tools-only installation of the same version, use `--force-reinstall --no-cache-dir --no-deps` with the Git URL if the dependencies are already installed. Remove the old standalone `sam3-trt-native` package before upgrading a two-package installation.

## Masks and scores

| Python method | Returns |
| --- | --- |
| `model.segment(rgb, text)` | One binary union mask and the number of accepted detections |
| `model.instances(rgb, text)` | Independent full-size masks and scores in query order |
| `model.crops(rgb, text)` | A tight rectangle, cropped mask and score for each detection |
| `model.labels(rgb, text)` | Demo label map with one winning query per pixel |
| `model.semantic(rgb, text)` | Binary mask from the semantic head, unavailable with `--instances-only` |

```python
for box, crop, score in model.crops(rgb, "cat", threshold=0.6):
    x, y, width, height = box
    print(box, crop.shape, score)
```

Binary masks are uint8 arrays with values 0 and 255. Overlaps are preserved. A detection can have an empty mask and a zero-area crop. Returned arrays stay valid across calls.

The score is the sigmoid of the query logit multiplied by the sigmoid of the presence logit. The scored methods keep detections above `threshold` and pixels above `mask_threshold` after resizing probabilities. Both default to 0.5 in Python. A per-call score threshold applies only to that request. Use `segment` when you only need the union. It combines accepted masks on the GPU and downloads one image.

## Multiple prompts per image

For repeated prompts, export the encoder and decoder from the same checkpoint and build both plans. The decoder export includes the tokenizer.

```bash
for mode in encoder decoder; do
    sam3-build "$mode"
done
```

```python
from sam3_trt import Detector

split = Detector(
    "exports/sam3_decoder/trt/model.plan",
    "exports/sam3_decoder/onnx/tokenizer.json",
    encoder="exports/sam3_encoder/trt/model.plan",
)
cats, dogs = split.instances_many(rgb, ["cat", "dog"])
```

Each result is a list of scored crops. The split model encodes the frame once per call and reuses its features for every prompt in order. A regular PCS plan supports the same method and runs the full model for each prompt.

## Boxes, points and refinement

Use the same mode name for export, plan building and `Tracker`. The runtime validates the plan when you load it.

```bash
sam3-build refine
```

```python
from sam3_trt import Tracker

prior, count = model.segment(rgb, "cat")
tracker = Tracker("exports/sam3_refine/trt/model.plan", "refine")
clicks = [(250, 230, 1), (10, 10, 0)]
mask = tracker.segment(rgb, [clicks], prior=prior if count else None)
```

| Mode | Prompt per object | Output |
| --- | --- | --- |
| `box` | One `(x1, y1, x2, y2)` rectangle | Label map, up to 32 objects |
| `points` | 1–32 `(x, y, label)` clicks | Label map, up to 32 objects |
| `refine` | 1–128 clicks and an optional binary prior | Binary mask, one object |

Pass one prompt per element of the list. Click labels are 1 for inclusion and 0 for exclusion. Coordinates use the original image unless you pass `prompt_size=(width, height)`. Background is 0 and object IDs start at 1. The refinement prior is resized to the prompt grid and mapped to logits from −8 to +8.

## C++

Link against `sam3_trt` and pass RGB `CV_8UC3` images. Rebuild clients of the former tracker library. The `sam3_tracker_trt` CMake alias remains available for source builds.

- `SAM3PCS::instances` returns scored crops. `segment` returns the union and count. The C++ constructor defaults to a score threshold of 0.3, as do both demos.
- For `instances_many`, pass the decoder path, score threshold, mask threshold and encoder path to `SAM3PCS`, then supply a vector of `SAM3Prompt` values.
- Use `SAM3TrackerBox` for boxes and `SAM3TrackerPoints` for points or refinement. For a refinement plan, use a mask threshold of 0.5 and call `interactive_segmentation(image, clicks, prior)`.

Serialize calls on each C++ model. The Python wrapper does this automatically and releases the GIL during inference.
