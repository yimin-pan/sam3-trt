# sam3-trt website

The [project page](https://yimin-pan.github.io/sam3-trt/) is a static site served from the `website` branch. Preview it from this directory with `python3 -m http.server 8000 --bind 127.0.0.1`, then open [localhost](http://127.0.0.1:8000/). No build step is needed.

## Demo assets

The viewer compares precomputed SAM 3 masks. All assets are local. The browser clips SVG contours over the [example photo](https://github.com/yimin-pan/sam3-trt/blob/main/assets/example.png) without running inference.

- **Instances and semantic masks** use the PCS ONNX export with `cat` and `basket`. The instance score threshold is 0.76 and the mask threshold is 0.5.
- **Boxes and points** use the highest-scoring masks from reference ONNX exports with a mask threshold of 0.3. These exports share the detector backbone and load the tracker's own `tracker_neck` weights. The box and point coordinates are in the SVG overlays.

The samples were generated with ONNX Runtime on CPU, separately from the benchmarks.

## Benchmarks

Keep the hardware table in sync with the main README. The expandable table shows earlier C++ results by mode on an RTX 5090.

[Geist and Geist Mono](https://github.com/vercel/geist-font) are bundled under the SIL Open Font License. See the [Geist](assets/Geist-LICENSE.txt) and [Geist Mono](assets/GeistMono-LICENSE.txt) notices.
