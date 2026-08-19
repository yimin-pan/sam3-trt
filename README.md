

# Segment Anything 3 (SAM 3) — TensorRT Inference

C++ inference for **SAM 3** using **TensorRT**. Builds shared libraries and executables for two modes: **SAM3 PCS** (instance / semantic segmentation with runtime text prompts from `.txt` token files) and **SAM3 Tracker** (interactive segmentation with runtime **box** or **points** prompts).

---

# SAM 3 Model Access

SAM 3 is a gated model.

1. Request access at **https://huggingface.co/facebook/sam3**
2. Set your Hugging Face token:

**Linux / Jetson:**
```bash
export HF_TOKEN=your_huggingface_token
# Persistent: echo 'export HF_TOKEN=...' >> ~/.bashrc && source ~/.bashrc
```

**Windows (system-wide, requires Administrator):**
```cmd
setx HF_TOKEN "your_huggingface_token" /M
```
Open a new terminal. For current session only: `set HF_TOKEN=your_huggingface_token`

---

# Dependencies

Setup is split into **Python** (ONNX export and prompt files) and **C++** (building and running TensorRT inference).


## Python setup

**Optional.** create a dedicated [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) environment for sam3:

```bash
conda create -n sam3 python=3.10 -y
conda activate sam3
```

Install the dependencies via pip
```bash
pip install .
```

## C++ setup

Required for building the project and running `trtexec` / the C++ example. You need **OpenCV**, **CUDA Toolkit**, and **TensorRT**. Ensure your **CUDA and TensorRT versions are compatible** (see [Troubleshooting](#troubleshooting)).

### Linux (Ubuntu / Debian)

```bash
sudo apt update
# OpenCV
sudo apt install -y libopencv-dev
# CUDA Toolkit: adjust version to match your TensorRT (see Troubleshooting)
sudo apt install -y cuda-toolkit-12-9
# TensorRT
sudo apt install -y tensorrt libnvinfer-dev libnvinfer-plugin-dev libnvonnxparsers-dev
```

### Jetson (JetPack)

CUDA and TensorRT are included in JetPack. Install OpenCV and dev packages:

```bash
sudo apt update
sudo apt install -y libopencv-dev
sudo apt install -y libnvinfer-dev libnvinfer-plugin-dev libnvonnxparsers-dev
```

### Windows

Install the three components and place them in the project root as below.

1. **CUDA Toolkit**  
   Download and run the [installer](https://developer.nvidia.com/cuda-downloads?target_os=Windows). Use a version supported by your TensorRT build (see [Troubleshooting](#troubleshooting)).

2. **TensorRT**  
   Download the [ZIP for Windows](https://developer.nvidia.com/tensorrt-download).  
   Extract into the **project root** in a folder named `TensorRT-<version>` (e.g. `TensorRT-10.15.1.29`). CMake will detect it automatically.

3. **OpenCV**  
   Download [the prebuilt package for Windows](https://github.com/opencv/opencv/releases) and extract into the **project root** in a folder named **`opencv`**.

---

# ONNX and TensorRT engine (one-time)

Export ONNX and build the `.plan` file **once** (or when you change the model / graph). You do **not** repeat this when switching text prompts.

## 1. Export ONNX

Use a Python environment with the [project dependencies](#python-setup) installed (e.g. after `pip install .`, or with `conda activate sam3` if you use the optional Conda env).

```bash
python scripts/export_sam3_pcs_onnx.py --prompt "cat"
python scripts/export_sam3_tracker_box_onnx.py
python scripts/export_sam3_tracker_points_onnx.py
```

This writes **`exports/sam3_pcs/onnx/model.onnx`** by default. The `--prompt` is also exported to **`exports/sam3_pcs/prompts/<prompt>.txt`**.

## 2. Build TensorRT engine

**Linux:**
```bash
trtexec --onnx=exports/sam3_pcs/onnx/model.onnx \
        --saveEngine=exports/sam3_pcs/trt/model.plan \
        --fp16 --verbose
trtexec --onnx=exports/sam3_tracker_box/onnx/model.onnx \
        --saveEngine=exports/sam3_tracker_box/trt/model.plan \
        --minShapes=pixel_values:1x3x1008x1008,input_boxes:1x1x4 \
        --optShapes=pixel_values:1x3x1008x1008,input_boxes:1x1x4 \
        --maxShapes=pixel_values:1x3x1008x1008,input_boxes:1x32x4 \
        --fp16 --verbose
trtexec --onnx=exports/sam3_tracker_points/onnx/model.onnx \
        --saveEngine=exports/sam3_tracker_points/trt/model.plan \
        --minShapes=pixel_values:1x3x1008x1008,input_points:1x1x1x2,input_labels:1x1x1 \
        --optShapes=pixel_values:1x3x1008x1008,input_points:1x1x1x2,input_labels:1x1x1 \
        --maxShapes=pixel_values:1x3x1008x1008,input_points:1x32x32x2,input_labels:1x32x32 \
        --fp16 --verbose
```

TRT 11 removed `--fp16`. To create an FP16 engine, install ModelOpt and autocast the ONNX model first:
```bash
pip install -U "nvidia-modelopt[onnx]"
python -m modelopt.onnx.autocast \
        --onnx_path exports/sam3_pcs/onnx/model.onnx \
        --data_max inf
trtexec --onnx=exports/sam3_pcs/onnx/model_autocast.onnx \
        --saveEngine=exports/sam3_pcs/trt/model.plan \
        --verbose
```

**Windows:**

Replace `trtexec` from Linux instructions with your actual TRT executable, e.g. `.\TensorRT-10.15.1.29\bin\trtexec.exe`.

---

# Regenerate prompt embeddings

At inference time the network expects **`input_ids`** and **`attention_mask`** (same layout as Hugging Face `Sam3Processor`). For each text prompt you want at runtime, generate a **two-line** text file:

- **Line 1:** space-separated `input_ids` (from the processor; typically `int64`)
- **Line 2:** space-separated `attention_mask`

Files are stored under **`exports/sam3_pcs/prompts/`** by default, named **`<prompt>.txt`** (the stem is the short prompt label, e.g. `cat` → `sam3_pcs/prompts/cat.txt`).

```bash
python scripts/sam3_generate_text_prompt.py --prompt "cat"
```

---

# Build and run (C++ examples)

After completing [C++ setup](#c-setup), [exporting ONNX and building the engine](#onnx-and-tensorrt-engine-one-time), and placing at least one prompt file under `sam3_pcs/prompts/`, build from the repo root.

Example and benchmark **sources** live under `examples/`; the CUDA library sources stay under `src/`.

## Build
```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release -j
```
If linking fails due to nvcc issue try:
```bash
export CUDACXX=/usr/local/cuda/bin/nvcc
```

## Run

Executables are written into `build/` on Linux, and into `build/Release/` on Windows.

| Executable | Description |
|------------|-------------|
| `example_instance_segmentation` | Instance segmentation (one mask per detected instance) |
| `example_semantic_segmentation` | Semantic segmentation (one mask per class) |
| `example_interactive_box_segmentation` | Interactive multi-box segmentation (accumulate N, Enter per box) |
| `example_interactive_points_segmentation` | Interactive multi-point / multi-object prompts (M per object, Enter per object) |
| `benchmark` | Benchmark inference (no visualization) |

**Usage:** `<executable> [image_path] [sam3_trt_path] [prompt_txt_path]`

All arguments are optional; CMake bakes in absolute defaults to the **repository** at configure time:

- **`image_path`** — Input image. Default: `assets/example.png`.
- **`sam3_trt_path`** — TensorRT engine (`.plan`). Default: `sam3_pcs/trt/model.plan`.
- **`prompt_txt_path`** — Prompt file from `sam3_generate_text_prompt.py` (two lines: `input_ids`, then `attention_mask`). Default: `sam3_pcs/prompts/cat.txt`.

`benchmark` additionally accepts optional `tracker_box_trt_path` and `tracker_points_trt_path` as arguments 4 and 5.

**Linux:**
```bash
cd build
./example_instance_segmentation
./example_semantic_segmentation
./example_interactive_box_segmentation
./example_interactive_points_segmentation
./benchmark
```

**Windows:**
```powershell
cd build
.\example_instance_segmentation.exe
.\example_semantic_segmentation.exe
.\example_interactive_box_segmentation.exe
.\example_interactive_points_segmentation.exe
.\benchmark.exe
```

---

# Troubleshooting

## CUDA and TensorRT version compatibility

TensorRT is built against specific CUDA (and cuDNN) versions. Using a mismatched CUDA toolkit can cause build failures, runtime errors, or subtle inference bugs.

- **Check the support matrix** for your TensorRT version: [NVIDIA TensorRT Support Matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html). Each release lists supported CUDA and cuDNN versions.
- **Match versions**: Install a CUDA toolkit version that is listed as supported for your TensorRT build (e.g. TensorRT 10.x often supports CUDA 12.x and 11.x; exact combinations vary by point release).
- **Linux**: If you install TensorRT via `apt`, use the CUDA toolkit version recommended for that distro/package (e.g. `cuda-toolkit-12-6` for recent Ubuntu with TensorRT 10).
- **Windows**: When downloading TensorRT from NVIDIA, pick the build that matches your installed CUDA version, or install CUDA to match the TensorRT package you have.
- **Errors to watch for**: `undefined symbol` or loader errors involving `cuda*` or `cudnn*`, or `trtexec`/engine build failures right after loading the ONNX, often indicate a CUDA/TensorRT mismatch. Resolve by aligning CUDA and TensorRT to a supported pair from the matrix.

---

# Acknowledgments

This project is based on and inspired by [SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT) by [dataplayer12](https://github.com/dataplayer12). Many thanks for their excellent work.
