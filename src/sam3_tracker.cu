#include "sam3_tracker.cuh"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

SAM3Tracker::SAM3Tracker(const std::string &engine_path, float mask_threshold)
    : engine_path_(engine_path), mask_threshold_(mask_threshold) {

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

SAM3Tracker::~SAM3Tracker() {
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
}

void SAM3Tracker::ensure_image_buffers_(int height, int width, int channels) {
  if (pinned_image_host_ptr_ && pinned_image_witdth_ == width &&
      pinned_image_height_ == height && pinned_image_channels_ == channels)
    return;
  unpin_image_buffers_();
  pin_image_buffers_(height, width, channels);
}

void SAM3Tracker::unpin_image_buffers_() {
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

void SAM3Tracker::pin_image_buffers_(int height, int width, int channels) {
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

void SAM3Tracker::set_tracker_input_(
    const SAM3TrackerBoxInput &box_input,
    const SAM3TrackerPointsInput &points_input) {
  if (box_input.N == 0 && points_input.N == 0) {
    throw std::runtime_error(
        "set_tracker_input: box_input.N and points_input.N cannot both be 0");
  }
  if (box_input.N != 0 && points_input.N != 0 &&
      box_input.N != points_input.N) {
    throw std::runtime_error(
        "set_tracker_input: box_input.N and points_input.N must match when "
        "both are used");
  }

  // Set trt input dims based on box_input and points_input
  trt_input_dims_map_["input_boxes"].d[1] = box_input.N;
  trt_ctx_->setInputShape("input_boxes", trt_input_dims_map_["input_boxes"]);
  trt_input_dims_map_["input_points"].d[1] = points_input.N;
  trt_input_dims_map_["input_points"].d[2] = points_input.M;
  trt_ctx_->setInputShape("input_points", trt_input_dims_map_["input_points"]);
  trt_input_dims_map_["input_labels"].d[1] = points_input.N;
  trt_input_dims_map_["input_labels"].d[2] = points_input.M;
  trt_ctx_->setInputShape("input_labels", trt_input_dims_map_["input_labels"]);

  // Copy data into buffers
  if (is_zerocopy_) {
    std::memcpy(trt_host_buffers_map_["input_boxes"], box_input.data(),
                box_input.bytes());
    std::memcpy(trt_host_buffers_map_["input_points"],
                points_input.points_data(), points_input.points_bytes());
    std::memcpy(trt_host_buffers_map_["input_labels"],
                points_input.labels_data(), points_input.labels_bytes());
  } else {
    cuda_check(cudaMemcpyAsync(trt_input_buffers_map_["input_boxes"],
                               box_input.data(), box_input.bytes(),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_boxes to device");
    cuda_check(cudaMemcpyAsync(trt_input_buffers_map_["input_points"],
                               points_input.points_data(),
                               points_input.points_bytes(),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_points to device");
    cuda_check(cudaMemcpyAsync(trt_input_buffers_map_["input_labels"],
                               points_input.labels_data(),
                               points_input.labels_bytes(),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_labels to device");
  }
}

cv::Mat
SAM3Tracker::interactive_segmentation(const cv::Mat &input_image,
                                      const SAM3TrackerInteractiveSpec &spec) {
  if (input_image.empty()) {
    throw std::runtime_error("interactive_segmentation: received empty image.");
  }
  const SAM3TrackerBoxInput &box_input = spec.boxes();
  const SAM3TrackerPointsInput &points_input = spec.points();

  // Copy image to pinned_image_host_ptr_
  ensure_image_buffers_(input_image.rows, input_image.cols,
                        input_image.channels());
  if (input_image.isContinuous())
    std::memcpy(pinned_image_host_ptr_, input_image.data, pinned_image_bytes_);
  else {
    for (int y = 0; y < input_image.rows; ++y)
      std::memcpy(pinned_image_host_ptr_ +
                      static_cast<size_t>(y) * input_image.cols * 3,
                  input_image.ptr(y),
                  static_cast<size_t>(input_image.cols) * 3);
  }

  // Preprocess image and save in trt input buffers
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

  set_tracker_input_(box_input, points_input);

  // Run inference
  trt_ctx_->enqueueV3(sam3_stream_);
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  // Postprocess: pred_masks (B, n, H, W), single H×W label map (ids 1..n, 0 =
  // bg); host output CV_8UC1
  const size_t n = box_input.N != 0 ? box_input.N : points_input.N;
  if (n == 0 || n > SAM3_TRACKER_MAX_OBJECTS) {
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
      BATCH_IDX, static_cast<int>(n), mask_threshold_);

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

cv::Mat
SAM3Tracker::interactive_segmentation(const cv::Mat &input,
                                      const SAM3TrackerBoxInput &box_input) {
  SAM3TrackerInteractiveBoxesOnly spec(box_input);
  return interactive_segmentation(input, spec);
}

cv::Mat SAM3Tracker::interactive_segmentation(
    const cv::Mat &input, const SAM3TrackerPointsInput &points_input) {
  SAM3TrackerInteractivePointsOnly spec(points_input);
  return interactive_segmentation(input, spec);
}

cv::Mat SAM3Tracker::interactive_segmentation(
    const cv::Mat &input, const SAM3TrackerBoxInput &box_input,
    const SAM3TrackerPointsInput &points_input) {
  SAM3TrackerInteractiveBoxAndPoints spec(box_input, points_input);
  return interactive_segmentation(input, spec);
}

void SAM3Tracker::load_engine_() {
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

void SAM3Tracker::allocate_io_buffers_() {
  int nb_io = trt_engine_->getNbIOTensors();

  // Allocate buffers for each input and output tensor
  for (int io_idx = 0; io_idx <= nb_io - 1; io_idx++) {
    const char *name = trt_engine_->getIOTensorName(io_idx);
    nvinfer1::TensorIOMode mode = trt_engine_->getTensorIOMode(name);

    // Compute size based on dtype and dims
    nvinfer1::Dims dims = trt_engine_->getTensorShape(name);
    nvinfer1::DataType dtype = trt_engine_->getTensorDataType(name);
    size_t nbytes = NV_DTYPE_TO_SIZE.at(dtype);
    trt_input_dims_map_[name] = dims;
    if (name == "input_boxes") {
      nbytes *= SAM3_TRACKER_MAX_OBJECTS * 4;
    } else if (name == "input_points") {
      nbytes *= SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS * 2;
    } else if (name == "input_labels") {
      nbytes *= SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS;
    } else if (name == "pred_masks") {
      nbytes *=
          SAM3_TRACKER_MAX_OBJECTS * SAM3_OUTMASK_WIDTH * SAM3_OUTMASK_HEIGHT;
    } else {
      for (int idx = 0; idx < dims.nbDims; idx++) {
        nbytes *= std::max(1, (int)dims.d[idx]);
      }
    }

    // Allocate host or device memory and attach to trt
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

    // Push buffer pointer to input or output vectors
    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      trt_input_buffers_map_[name] = gpu_buf;
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
      trt_output_buffers_map_[name] = gpu_buf;
    }
  }
}
