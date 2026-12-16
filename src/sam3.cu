#include "sam3.cuh"

#include <algorithm>
#include <cstring>

SAM3::SAM3(const std::string &engine_path) : SAM3(engine_path, nullptr) {}

SAM3::SAM3(const std::string &engine_path, const SAM3 *consumer) : engine_path_(engine_path) {
  trt_runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
      nvinfer1::createInferRuntime(trt_logger));
  if (!trt_runtime_)
    throw std::runtime_error("Cannot create TensorRT runtime");
  load_engine_();
  if (!trt_engine_)
    throw std::runtime_error("Cannot deserialize TensorRT plan " + engine_path_);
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

  int gpu, is_integrated;
  cuda_check(cudaGetDevice(&gpu), " getting GPU device");
  cuda_check(cudaDeviceGetAttribute(&is_integrated, cudaDevAttrIntegrated, gpu),
             " checking for zero-copy property");
  is_zerocopy_ = (is_integrated > 0);

  cuda_check(cudaStreamCreate(&sam3_stream_), "creating CUDA stream for SAM3");
  allocate_io_buffers_(consumer);
}

SAM3::~SAM3() {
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

void SAM3::ensure_image_buffers_(int height, int width, int channels) {
  if (pinned_image_host_ptr_ && pinned_image_witdth_ == width &&
      pinned_image_height_ == height && pinned_image_channels_ == channels)
    return;
  unpin_image_buffers_();
  pin_image_buffers_(height, width, channels);
}

void SAM3::unpin_image_buffers_() {
  if (!pinned_image_host_ptr_)
    return;
  cuda_check(cudaFreeHost(pinned_image_host_ptr_), "cudaFreeHost pinned input");
  pinned_image_host_ptr_ = nullptr;
  pinned_image_witdth_ = pinned_image_height_ = 0;
  if (!is_zerocopy_) {
    cuda_check(cudaFree(pinned_image_device_ptr_), "freeing dGPU opencv input");
  }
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
  char *engine_data = (char *)malloc(file_size);
  std::ifstream file(engine_path_, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("File " + engine_path_ +
                             " could not be opened. Please check permissions");
  }
  file.read(engine_data, file_size);
  file.close();
  trt_engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
      trt_runtime_->deserializeCudaEngine(engine_data, file_size));
  free((void *)engine_data);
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

    // A split encoder writes directly into the decoder's feature buffers.
    // Borrowed addresses stay out of the owning allocation maps.
    if (consumer && mode == nvinfer1::TensorIOMode::kOUTPUT) {
      auto target = consumer->trt_input_dims_map_.at(name);
      if (target.nbDims != dims.nbDims ||
          !std::equal(dims.d, dims.d + dims.nbDims, target.d) ||
          dtype != consumer->trt_engine_->getTensorDataType(name))
        throw std::runtime_error(std::string("Incompatible image feature: ") + name);
      trt_ctx_->setTensorAddress(name, consumer->trt_input_buffers_map_.at(name));
      continue;
    }
    void *gpu_buf = nullptr;
    if (is_zerocopy_) {
      void *host_buf = nullptr;
      cuda_check(cudaHostAlloc(&host_buf, nbytes, cudaHostAllocMapped),
                 " allocating pinned io buffer (zerocopy)");
      std::memset(host_buf, 0, nbytes);
      cuda_check(cudaHostGetDevicePointer(&gpu_buf, host_buf, 0),
                 " device pointer for zerocopy io buffer");
      trt_host_buffers_map_[name] = host_buf;
    } else {
      cuda_check(cudaMalloc(&gpu_buf, nbytes),
                 " allocating GPU io buffer (dGPU)");
      cudaMemset(gpu_buf, 0, nbytes);
    }
    trt_ctx_->setTensorAddress(name, gpu_buf);

    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      trt_input_buffers_map_[name] = gpu_buf;
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
      trt_output_buffers_map_[name] = gpu_buf;
    }
  }
}
