# Segment Anything 3 (SAM 3) — TensorRT Inference

C++ inference for **SAM 3** using **TensorRT**. Builds a shared library and an executable that runs instance segmentation on a single image.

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

Setup is split into **Python** (ONNX export) and **C++** (building and running TensorRT inference).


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
sudo apt install -y cuda-toolkit-12-6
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

# Generate Inference Plan

You need a **TensorRT engine** (`.plan`) before running the C++ app. Do this once per prompt (or when you change the prompt).

## 1. Export ONNX

Use a Python environment with the [project dependencies](#python-setup) installed (e.g. after `pip install -e .`, or with `conda activate sam3` if you use the optional Conda env).

```bash
mkdir -p onnx_tensorrt
python scripts/onnx_export.py --prompt "cat" --onnx_save_path onnx_tensorrt/sam3.onnx
```

## 2. Build TensorRT engine

**Linux / macOS** (backslash line continuation):
```bash
trtexec --onnx=onnx_tensorrt/sam3.onnx \
        --saveEngine=onnx_tensorrt/sam3_fp16.plan \
        --fp16 --verbose
```

**Windows**:
```powershell
.\TensorRT-10.15.1.29\bin\trtexec.exe --onnx=onnx_tensorrt/sam3.onnx --saveEngine=onnx_tensorrt/sam3_fp16.plan --fp16 --verbose
```
Adjust `TensorRT-10.15.1.29` to your TensorRT folder name if version is different.

---

# Build and run (C++ examples)

After completing [C++ setup](#c-setup) and [generating a TensorRT engine](#generate-inference-plan), build the project from the repo root.

## Build


**Linux / macOS:**
```bash
mkdir -p build_cpp && cd build_cpp
cmake ..
cmake --build . -j --config Release
```

## Run

Executables are written into `build/` on Linux/macOS, and into `build/Release/` or `build/Debug/` on Windows. From that directory:

| Executable | Description |
|------------|-------------|
| `example_instance_segmentation` | Instance segmentation (one mask per detected instance) |
| `example_semantic_segmentation` | Semantic segmentation (one mask per class) |
| `benchmark` | Benchmark inference (no visualization) |

**Usage:** `<executable> <image_path> [sam3_trt_path]`

- `image_path` — Input image (e.g. JPEG or PNG).
- `sam3_trt_path` — (Optional) Path to the TensorRT engine (`.plan`). If omitted, the app may use a built-in default path; pass the engine you built (e.g. `onnx_tensorrt/sam3_fp16.plan`) for correct results.

**Examples (Linux/macOS):**
```bash
cd build
./example_instance_segmentation ../assets/cats.png ../onnx_tensorrt/sam3_fp16.plan
./example_semantic_segmentation ../assets/cats.png ../onnx_tensorrt/sam3_fp16.plan
./benchmark ../assets/cats.png ../onnx_tensorrt/sam3_fp16.plan
```

**Windows:** run from `build\Release\` (or `build\Debug\` for a Debug build):
```powershell
.\example_instance_segmentation.exe ..\assets\cats.png ..\onnx_tensorrt\sam3_fp16.plan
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

This project is built on top of [SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT). Many thanks to [dataplayer12](https://github.com/dataplayer12) and all contributors for the TensorRT engine workflow, C++/CUDA inference library, and ONNX export tooling for Meta AI’s Segment Anything 3 model. 
