# Using SAM 3 TRT

Start with the [installation and demo](../README.md#run-the-demos). The examples below reuse the RGB image and detector from the [Python example](../README.md#python).

**Upgrading tracker plans** — Re-export and rebuild `box`, `points` and `refine` plans made before the tracker weight fix. The corrected exports use the tracker's own feature pyramid. Existing PCS plans are unaffected.

## Generate a plan from Python

The `sam3-export` and `sam3-build` commands call these Python functions. You can also call them directly from a setup script.

```python
from sam3_trt.export import export_onnx
from sam3_trt.build import build_engine

onnx_path = export_onnx("pcs")
plan_path = build_engine(onnx_path, "exports/sam3_pcs/trt/model.plan")
```

Export writes the FP32 model, external weights and text tokenizer together. Build on the target GPU. The default is FP16. Pass `precision="fp32"` to `build_engine` for FP32. Inference loads the finished plan through pybind11.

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
    sam3-export "$mode"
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
sam3-export refine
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
