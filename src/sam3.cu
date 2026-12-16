#include "sam3.cuh"
#include "sam3_prompt.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>

SAM3::SAM3(const std::string &engine_path) : SAM3(engine_path, Plan::Generic) {}

SAM3::SAM3(const std::string &engine_path, Plan plan, const SAM3 *consumer)
    : engine_path_(engine_path) {
  // Fail cleanly on machines without a usable driver before initializing TRT.
  int gpu, is_integrated;
  cuda_check(cudaGetDevice(&gpu), "getting GPU device");
  cuda_check(cudaDeviceGetAttribute(&is_integrated, cudaDevAttrIntegrated, gpu),
             "checking for zero-copy support");
  is_zerocopy_ = is_integrated > 0;

  trt_runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
      nvinfer1::createInferRuntime(trt_logger));
  if (!trt_runtime_)
    throw std::runtime_error("Cannot create TensorRT runtime");
  load_engine_();
  if (!trt_engine_)
    throw std::runtime_error("Cannot deserialize TensorRT plan " + engine_path_);
  validate_plan_(plan);
  trt_ctx_ = std::unique_ptr<nvinfer1::IExecutionContext>(
      trt_engine_->createExecutionContext());
  if (!trt_ctx_)
    throw std::runtime_error("Cannot create TensorRT execution context");
  const int nb_io = trt_engine_->getNbIOTensors();
  for (int io_idx = 0; io_idx < nb_io; ++io_idx) {
    const char *name = trt_engine_->getIOTensorName(io_idx);
    const std::string tensor_name = name ? std::string(name) : std::string();
    if (tensor_name == "input_boxes" || tensor_name == "input_points" ||
        tensor_name == "input_labels") {
      is_tracker_engine_ = true;
      break;
    }
  }

  cuda_check(cudaStreamCreate(&sam3_stream_), "creating CUDA stream for SAM3");
  try {
    allocate_io_buffers_(consumer);
  } catch (...) {
    // The destructor does not run if this constructor fails.
    release_buffers_();
    throw;
  }
}

// The CUDA kernels and prompt copies require these exact, contiguous layouts.
// Check the complete contract before allocating buffers or borrowing features.
void SAM3::validate_plan_(Plan plan) const {
  if (plan == Plan::Generic)
    return;
  using Type = nvinfer1::DataType;
  using Mode = nvinfer1::TensorIOMode;
  constexpr auto input = Mode::kINPUT, output = Mode::kOUTPUT;
  int checked = 0;
  auto require = [&](const char *name, Mode mode, Type type,
                     std::initializer_list<int> shape) {
    const auto dims = trt_engine_->getTensorShape(name);
    if (trt_engine_->getTensorIOMode(name) != mode ||
        dims.nbDims != static_cast<int>(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), dims.d) ||
        trt_engine_->getTensorDataType(name) != type ||
        trt_engine_->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
        trt_engine_->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR)
      throw std::runtime_error(std::string("Incompatible TensorRT tensor: ") + name);
    ++checked;
  };
  if (plan != Plan::Decoder)
    require("pixel_values", input, Type::kFLOAT,
            {1, 3, SAM3_INPUT_HEIGHT, SAM3_INPUT_WIDTH});
  if (plan == Plan::Encoder || plan == Plan::Decoder) {
    const auto mode = plan == Plan::Encoder ? output : input;
    require("feature0", mode, Type::kFLOAT, {1, 256, 288, 288});
    require("feature1", mode, Type::kFLOAT, {1, 256, 144, 144});
    require("feature2", mode, Type::kFLOAT, {1, 256, 72, 72});
    require("position", mode, Type::kFLOAT, {1, 256, 72, 72});
  }
  constexpr int h = SAM3_OUTMASK_HEIGHT, w = SAM3_OUTMASK_WIDTH;
  if (plan == Plan::PCS || plan == Plan::Decoder) {
    require("input_ids", input, Type::kINT64, {1, SAM3Prompt::length});
    require("attention_mask", input, Type::kINT64, {1, SAM3Prompt::length});
    require("pred_logits", output, Type::kFLOAT, {1, SAM3_NUM_MASKS});
    require("presence_logits", output, Type::kFLOAT, {1, 1});
    require("pred_masks", output, Type::kFLOAT, {1, SAM3_NUM_MASKS, h, w});
    if (trt_engine_->getTensorIOMode("semantic_seg") != Mode::kNONE)
      require("semantic_seg", output, Type::kFLOAT, {1, 1, h, w});
  } else if (plan == Plan::Boxes || plan == Plan::Points) {
    const bool refine = plan == Plan::Points &&
                        trt_engine_->getTensorIOMode("prior") == input;
    if (plan == Plan::Boxes) {
      require("input_boxes", input, Type::kFLOAT, {1, -1, 4});
    } else {
      const int objects = refine ? 1 : -1;
      require("input_points", input, Type::kFLOAT, {1, objects, -1, 2});
      require("input_labels", input, Type::kINT64, {1, objects, -1});
    }
    if (refine) {
      require("prior", input, Type::kFLOAT, {1, 1, h, w});
      require("has_prior", input, Type::kBOOL, {1});
      require("pred_masks", output, Type::kFLOAT, {1, 1, 1, h, w});
    } else {
      require("pred_masks", output, Type::kFLOAT,
              {1, -1, SAM3_TRACKER_NUM_MASK, h, w});
      require("iou_scores", output, Type::kFLOAT, {1, -1, SAM3_TRACKER_NUM_MASK});
    }
  }
  if (checked != trt_engine_->getNbIOTensors())
    throw std::runtime_error("Unexpected TensorRT tensors in " + engine_path_);
}

SAM3::~SAM3() { release_buffers_(); }

void SAM3::release_buffers_() noexcept {
  unpin_image_buffers_();
  if (is_zerocopy_) {
    for (auto &[name, p] : trt_host_buffers_map_) {
      if (p)
        cudaFreeHost(p);
    }
  } else {
    for (auto &[name, p] : trt_input_buffers_map_) {
      if (p)
        cudaFree(p);
    }
    for (auto &[name, p] : trt_output_buffers_map_) {
      if (p)
        cudaFree(p);
    }
  }
  cudaStreamDestroy(sam3_stream_);
}

void SAM3::upload_input_(const char *name, const void *src, size_t bytes) {
  if (is_zerocopy_)
    std::memcpy(trt_host_buffers_map_.at(name), src, bytes);
  else
    cuda_check(cudaMemcpyAsync(trt_input_buffers_map_.at(name), src, bytes,
                               cudaMemcpyHostToDevice, sam3_stream_), name);
}

void SAM3::ensure_image_buffers_(int height, int width, int channels) {
  if (pinned_image_host_ptr_ && pinned_image_device_ptr_ &&
      pinned_image_witdth_ == width &&
      pinned_image_height_ == height && pinned_image_channels_ == channels)
    return;
  unpin_image_buffers_();
  pin_image_buffers_(height, width, channels);
}

void SAM3::unpin_image_buffers_() noexcept {
  if (!pinned_image_host_ptr_)
    return;
  cudaFreeHost(pinned_image_host_ptr_);
  pinned_image_host_ptr_ = nullptr;
  pinned_image_witdth_ = pinned_image_height_ = 0;
  if (!is_zerocopy_ && pinned_image_device_ptr_)
    cudaFree(pinned_image_device_ptr_);
  pinned_image_device_ptr_ = nullptr;
}

void SAM3::pin_image_buffers_(int height, int width, int channels) {
  pinned_image_witdth_ = width;
  pinned_image_height_ = height;
  pinned_image_channels_ = channels;
  pinned_image_bytes_ = static_cast<size_t>(height) *
                        static_cast<size_t>(width) *
                        static_cast<size_t>(channels);
  const unsigned int flags =
      is_zerocopy_ ? cudaHostAllocMapped : cudaHostAllocDefault;
  cuda_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_image_host_ptr_),
                           pinned_image_bytes_, flags),
             "cudaHostAlloc pinned input");
  if (is_zerocopy_) {
    cuda_check(cudaHostGetDevicePointer(
                   reinterpret_cast<void **>(&pinned_image_device_ptr_),
                   pinned_image_host_ptr_, 0),
               "getting device pointer for zerocopy input");
  } else {
    cuda_check(cudaMalloc(&pinned_image_device_ptr_, pinned_image_bytes_),
               "allocating dGPU input buffer");
  }
}

void SAM3::preprocess_input_image_(const cv::Mat &input_image) {
  if (input_image.empty() || input_image.type() != CV_8UC3) {
    throw std::runtime_error("Expected a nonempty CV_8UC3 RGB image.");
  }
  ensure_image_buffers_(input_image.rows, input_image.cols,
                        input_image.channels());
  if (input_image.isContinuous()) {
    std::memcpy(pinned_image_host_ptr_, input_image.data, pinned_image_bytes_);
  } else {
    for (int y = 0; y < input_image.rows; ++y) {
      std::memcpy(pinned_image_host_ptr_ +
                      static_cast<size_t>(y) * input_image.cols * 3,
                  input_image.ptr(y),
                  static_cast<size_t>(input_image.cols) * 3);
    }
  }
  const unsigned tile_width = bsize_.x;
  const unsigned tile_height = bsize_.y;
  gsize_.x = (SAM3_INPUT_WIDTH + tile_width - 1) / tile_width;
  gsize_.y = (SAM3_INPUT_HEIGHT + tile_height - 1) / tile_height;
  if (!is_zerocopy_) {
    cuda_check(cudaMemcpyAsync(pinned_image_device_ptr_, pinned_image_host_ptr_,
                               pinned_image_bytes_, cudaMemcpyHostToDevice,
                               sam3_stream_),
               "async memcpy input to device");
  }
  preprocess<<<gsize_, bsize_, 0, sam3_stream_>>>(
      pinned_image_device_ptr_,
      static_cast<float *>(trt_input_buffers_map_["pixel_values"]),
      input_image.cols, input_image.rows, 3);
}

void SAM3::load_engine_() {
  size_t file_size = std::filesystem::file_size(engine_path_);
  if (file_size == 0) {
    throw std::runtime_error("Engine file is empty");
  }
  std::ifstream file(engine_path_, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("File " + engine_path_ +
                             " could not be opened. Please check permissions");
  }
  std::unique_ptr<char[]> engine_data(new char[file_size]);
  if (!file.read(engine_data.get(), file_size))
    throw std::runtime_error("Failed to read TensorRT plan " + engine_path_);
  trt_engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
      trt_runtime_->deserializeCudaEngine(engine_data.get(), file_size));
}

size_t SAM3::tensor_nbytes_(const std::string &name, const nvinfer1::Dims &dims,
                            size_t dtype_bytes) const {
  // Tracker use dynamic input dimensions, allocate fixed max. buffer size.
  if (is_tracker_engine_) {
    if (name == "input_boxes") {
      return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * 4;
    }
    if (name == "input_points") {
      return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS *
             2;
    }
    if (name == "input_labels") {
      return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS;
    }
    if (name == "pred_masks" && dims.d[1] == -1) {
      return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_NUM_MASK *
             SAM3_OUTMASK_WIDTH * SAM3_OUTMASK_HEIGHT;
    }
    if (name == "iou_scores") {
      return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_NUM_MASK;
    }
  }

  size_t nbytes = dtype_bytes;
  for (int idx = 0; idx < dims.nbDims; ++idx) {
    nbytes *= static_cast<size_t>(std::max(1, static_cast<int>(dims.d[idx])));
  }
  return nbytes;
}

void SAM3::allocate_io_buffers_(const SAM3 *consumer) {
  const int nb_io = trt_engine_->getNbIOTensors();
  for (int io_idx = 0; io_idx < nb_io; ++io_idx) {
    const char *name = trt_engine_->getIOTensorName(io_idx);
    const nvinfer1::TensorIOMode mode = trt_engine_->getTensorIOMode(name);

    nvinfer1::Dims dims = trt_engine_->getTensorShape(name);
    const nvinfer1::DataType dtype = trt_engine_->getTensorDataType(name);
    const size_t nbytes =
        tensor_nbytes_(name, dims, NV_DTYPE_TO_SIZE.at(dtype));
    trt_input_dims_map_[name] = dims;

    // Register ownership before the first fallible call. Encoder outputs
    // borrow the validated decoder inputs and stay out of the owning maps.
    void *address;
    if (consumer && mode == nvinfer1::TensorIOMode::kOUTPUT) {
      address = consumer->trt_input_buffers_map_.at(name);
    } else {
      auto &gpu_buf = mode == nvinfer1::TensorIOMode::kINPUT
                          ? trt_input_buffers_map_[name]
                          : trt_output_buffers_map_[name];
      if (is_zerocopy_) {
        auto &host_buf = trt_host_buffers_map_[name];
        cuda_check(cudaHostAlloc(&host_buf, nbytes, cudaHostAllocMapped),
                   "allocating mapped IO buffer");
        std::memset(host_buf, 0, nbytes);
        cuda_check(cudaHostGetDevicePointer(&gpu_buf, host_buf, 0),
                   "getting mapped IO address");
      } else {
        cuda_check(cudaMalloc(&gpu_buf, nbytes), "allocating device IO buffer");
        cuda_check(cudaMemset(gpu_buf, 0, nbytes), "clearing device IO buffer");
      }
      address = gpu_buf;
    }
    if (!trt_ctx_->setTensorAddress(name, address))
      throw std::runtime_error(std::string("Cannot bind TensorRT tensor: ") + name);
  }
}
