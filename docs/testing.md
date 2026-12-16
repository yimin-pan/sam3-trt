# Testing SAM 3 TRT

## Python

Run from the repository root. The reference implementation uses CUDA-enabled PyTorch and the TensorRT Python bindings. It is available through `sam3_trt.pcs.Detector` and `sam3_trt.tracker.Tracker`. The demo uses this implementation when the native extension is absent.

```bash
python -m pip install ".[runtime,export,fp16]" pytest
python -m pytest -q tests
```

CPU tests cover prompt encoding, export contracts, FP16 mask selection, input validation and demo controls. To check the exported tokenizer against the original processor, cache the checkpoint first and set `SAM3_TOKENIZER`.

## GPU parity

Install the [native extension](../README.md#python) and build the plans you want to test. The native tests find plans in their default export directories. You can also specify `SAM3_PLAN`, `SAM3_BOX_PLAN`, `SAM3_POINTS_PLAN`, `SAM3_REFINE_PLAN`, `SAM3_ENCODER_PLAN` and `SAM3_DECODER_PLAN` individually.

```bash
export SAM3_PLAN="$PWD/exports/sam3_pcs/trt/model.plan"
export SAM3_TOKENIZER="$PWD/exports/sam3_pcs/onnx/tokenizer.json"
export SAM3_POINTS_PLAN="$PWD/exports/sam3_tracker_points/trt/model.plan"
export SAM3_REFINE_PLAN="$PWD/exports/sam3_refine/trt/model.plan"
python -m pytest -q -rs tests
```

The parity tests compare the native and reference runtimes on the same plans, with a minimum mask IoU of 0.98 and absolute score tolerance of 0.02. Other tests cover overlapping crops, the GPU union, repeated prompts and mask priors. Check the skip summary for missing plans or dependencies.

## C++

Install GoogleTest and select the GPU architecture used in the [demo build](../README.md#run-the-demos). The GPU tests use the environment variables above.

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=$arch -DSAM3_WITH_TOKENIZER=OFF -DSAM3_BUILD_TESTS=ON
cmake --build build --target test_runtime test_demo
ctest --test-dir build --output-on-failure
./build/test_demo
```

For C++ tokenizer parity, configure with `-DSAM3_WITH_TOKENIZER=ON`, build `test_tokenizer` and set `SAM3_CPP_TOKENIZER="$PWD/build/test_tokenizer"` in the Python test environment.
