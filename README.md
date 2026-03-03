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

You need **OpenCV**, **CUDA Toolkit**, and **TensorRT**. Install per platform below.

## Linux (Ubuntu / Debian)

Install via apt:

```bash
sudo apt update
# OpenCV
sudo apt install -y libopencv-dev
# CUDA Toolkit: adjust version accordingly
sudo apt install -y cuda-toolkit-12-6  
# TensorRT
sudo apt install -y tensorrt libnvinfer-dev libnvinfer-plugin-dev libnvonnxparsers-dev
```
---

## Jetson (JetPack)

CUDA and TensorRT are included in JetPack. You mainly need OpenCV and dev packages.

```bash
sudo apt update
sudo apt install -y libopencv-dev
sudo apt install -y libnvinfer-dev libnvinfer-plugin-dev libnvonnxparsers-dev
```

---

## Windows

Everything is manual: install the three components, then put the right folders in the project root.

1. **CUDA Toolkit**  
   Download and run the [installer](https://developer.nvidia.com/cuda-downloads?target_os=Windows).

2. **TensorRT**  
   Download the [ZIP for Windows](https://developer.nvidia.com/tensorrt-download).  
   Extract it into the **project root** in a folder named `TensorRT-<version>` (e.g. `TensorRT-10.15.1.29`). CMake will detect it automatically.

3. **OpenCV**  
   Download [the prebuilt package for Windows](https://github.com/opencv/opencv/releases) and extract it into the **project root** in a folder named **`opencv`**.

---

# Generate Inference Plan

You need a **TensorRT engine** (`.plan`) before running the C++ app. Do this once per prompt (or when you change the prompt).

## 1. Export ONNX

Requires a Python environment with **PyTorch**, **onnx** and **transformers**.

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

# Run Example

```bash
./example <image_path> [sam3_trt_path]
# e.g
./example assets/cats.png
```

- `image_path`: path to the input image
- `sam3_trt_path` (optional): path to the inference plan

On Windows, run from `build\Release\` or `build\Debug\` with cmd or PowerShell.

---

# Acknowledgments

This project is built on top of [SAM3-TensorRT](https://github.com/dataplayer12/SAM3-TensorRT). Many thanks to [dataplayer12](https://github.com/dataplayer12) and all contributors for the TensorRT engine workflow, C++/CUDA inference library, and ONNX export tooling for Meta AI’s Segment Anything 3 model. 
