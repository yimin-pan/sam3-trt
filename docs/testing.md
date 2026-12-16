# Testing SAM 3 TRT

## Python

Run from the repository root. The export tests use PyTorch and ONNX. The inference tests use the C++ runtime through pybind11.

```bash
python -m pip install -Cwheel.cmake=false ".[export]" pytest opencv-python
python -m pytest -q tests
```

This tools-only command is for a separate CPU test environment. Omit `-Cwheel.cmake=false` to include the C++ extension. CPU tests cover prompt encoding, export contracts, ONNX reuse, FP16 mask selection, input validation and demo controls. To compare the tokenizer with the original, cache the checkpoint first and set `SAM3_TOKENIZER`.

## GPU inference

Install the [Python bindings](../README.md#install) and build the plans you want to test. The tests find plans in their default export directories. You can also specify `SAM3_PLAN`, `SAM3_BOX_PLAN`, `SAM3_POINTS_PLAN`, `SAM3_REFINE_PLAN`, `SAM3_ENCODER_PLAN` and `SAM3_DECODER_PLAN` individually.

```bash
export SAM3_PLAN="$PWD/exports/sam3_pcs/trt/model.plan"
export SAM3_TOKENIZER="$PWD/exports/sam3_pcs/onnx/tokenizer.json"
export SAM3_POINTS_PLAN="$PWD/exports/sam3_tracker_points/trt/model.plan"
export SAM3_REFINE_PLAN="$PWD/exports/sam3_refine/trt/model.plan"
python -m pytest -q -rs tests
```

The tests compare split and single-plan masks, verify that the GPU union matches the individual masks, and exercise prompt switching, tracker inputs and mask priors. Check the skip summary for missing plans or dependencies.

## C++

Install GoogleTest. The GPU tests use the environment variables above.

```bash
cmake -S . -B build -DSAM3_WITH_TOKENIZER=OFF -DSAM3_BUILD_TESTS=ON
cmake --build build --target test_runtime test_demo
ctest --test-dir build --output-on-failure
./build/test_demo
```

For C++ tokenizer parity, configure with `-DSAM3_WITH_TOKENIZER=ON`, build `test_tokenizer` and set `SAM3_CPP_TOKENIZER="$PWD/build/test_tokenizer"` in the Python test environment.
