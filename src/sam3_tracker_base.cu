#include "sam3_tracker_base.cuh"

#include <algorithm>
#include <cstring>

SAM3TrackerBase::SAM3TrackerBase(const std::string &engine_path,
                                 float mask_threshold)
    : mask_threshold_(mask_threshold), engine_path_(engine_path) {
  cuda_check(cudaStreamCreate(&sam3_stream_), "creating CUDA stream for SAM3");

  trt_runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
      nvinfer1::createInferRuntime(trt_logger));
  load_engine_();
  trt_ctx_ = std::unique_ptr<nvinfer1::IExecutionContext>(
      trt_engine_->createExecutionContext());

  int gpu, is_integrated;
  cuda_check(cudaGetDevice(&gpu), " getting GPU device");
  cuda_check(cudaDeviceGetAttribute(&is_integrated, cudaDevAttrIntegrated, gpu),
             " checking for zero-copy property");
  is_zerocopy_ = (is_integrated > 0);

  allocate_io_buffers_();
}

SAM3TrackerBase::~SAM3TrackerBase() {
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

void SAM3TrackerBase::ensure_image_buffers_(int height, int width, int channels) {
  if (pinned_image_host_ptr_ && pinned_image_witdth_ == width &&
      pinned_image_height_ == height && pinned_image_channels_ == channels)
    return;
  unpin_image_buffers_();
  pin_image_buffers_(height, width, channels);
}

void SAM3TrackerBase::unpin_image_buffers_() {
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

void SAM3TrackerBase::pin_image_buffers_(int height, int width, int channels) {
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

void SAM3TrackerBase::preprocess_input_image_(const cv::Mat &input_image) {
  if (input_image.empty()) {
    throw std::runtime_error("interactive_segmentation: received empty image.");
  }
  ensure_image_buffers_(input_image.rows, input_image.cols, input_image.channels());
  if (input_image.isContinuous()) {
    std::memcpy(pinned_image_host_ptr_, input_image.data, pinned_image_bytes_);
  } else {
    for (int y = 0; y < input_image.rows; ++y) {
      std::memcpy(pinned_image_host_ptr_ +
                      static_cast<size_t>(y) * input_image.cols * 3,
                  input_image.ptr(y), static_cast<size_t>(input_image.cols) * 3);
    }
  }
  gsize_.x =
      (SAM3_INPUT_WIDTH + bsize_.x - 1) / (THREAD_COARSENING_FACTOR * bsize_.x);
  gsize_.y = (SAM3_INPUT_HEIGHT + bsize_.y - 1) /
             (THREAD_COARSENING_FACTOR * bsize_.y);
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

cv::Mat SAM3TrackerBase::run_and_postprocess_(const cv::Mat &input_image,
                                              size_t n_objects) {
  trt_ctx_->enqueueV3(sam3_stream_);
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  if (n_objects == 0 || n_objects > SAM3_TRACKER_MAX_OBJECTS) {
    throw std::runtime_error(
        std::string("interactive_segmentation: object count n must be in 1..") +
        std::to_string(SAM3_TRACKER_MAX_OBJECTS));
  }
  const int W = SAM3_OUTMASK_WIDTH;
  const int H = SAM3_OUTMASK_HEIGHT;
  const size_t label_bytes =
      static_cast<size_t>(W) * static_cast<size_t>(H) * sizeof(uint8_t);
  uint8_t *label_map_device = nullptr;
  cuda_check(cudaMalloc(&label_map_device, label_bytes),
             "cudaMalloc label_map_device");
  cuda_check(cudaMemsetAsync(label_map_device, 0, label_bytes, sam3_stream_),
             "memset label_map_device");
  dim3 block(16, 16, 1);
  dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
  postprocess_interactive_segmentation<<<grid, block, 0, sam3_stream_>>>(
      label_map_device,
      static_cast<const float *>(trt_output_buffers_map_["pred_masks"]), W, H,
      BATCH_IDX, static_cast<int>(n_objects), mask_threshold_);

  cv::Mat label_map_cv(H, W, CV_8UC1);
  cuda_check(cudaMemcpyAsync(label_map_cv.data, label_map_device, label_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy label_map_device -> host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync interactive masks");
  cudaFree(label_map_device);
  cv::resize(label_map_cv, label_map_cv,
             cv::Size(input_image.cols, input_image.rows), 0, 0,
             cv::INTER_NEAREST);
  return label_map_cv;
}

void SAM3TrackerBase::load_engine_() {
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

void SAM3TrackerBase::allocate_io_buffers_() {
  const int nb_io = trt_engine_->getNbIOTensors();
  for (int io_idx = 0; io_idx < nb_io; ++io_idx) {
    const char *name = trt_engine_->getIOTensorName(io_idx);
    const nvinfer1::TensorIOMode mode = trt_engine_->getTensorIOMode(name);

    nvinfer1::Dims dims = trt_engine_->getTensorShape(name);
    const nvinfer1::DataType dtype = trt_engine_->getTensorDataType(name);
    size_t nbytes = NV_DTYPE_TO_SIZE.at(dtype);
    trt_input_dims_map_[name] = dims;
    if (std::string(name) == "input_boxes") {
      nbytes *= SAM3_TRACKER_MAX_OBJECTS * 4;
    } else if (std::string(name) == "input_points") {
      nbytes *= SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS * 2;
    } else if (std::string(name) == "input_labels") {
      nbytes *= SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS;
    } else if (std::string(name) == "pred_masks") {
      nbytes *=
          SAM3_TRACKER_MAX_OBJECTS * SAM3_OUTMASK_WIDTH * SAM3_OUTMASK_HEIGHT;
    } else {
      for (int idx = 0; idx < dims.nbDims; ++idx) {
        nbytes *= static_cast<size_t>(std::max(1, static_cast<int>(dims.d[idx])));
      }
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
