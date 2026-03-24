#include "sam3.cuh"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

SAM3::SAM3(const std::string &engine_path, float score_threshold,
           float mask_threshold)
    : engine_path_(engine_path), score_threshold_(score_threshold),
      mask_threshold_(mask_threshold) {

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

void SAM3::set_prompt(const SAM3Prompt &prompt) {
  if (prompt_ == prompt.prompt)
    return;
  prompt_ = prompt.prompt;
  size_t bytes = SAM3_PROMPT_EMBEDDING_DIM * sizeof(int64_t);
  if (is_zerocopy_) {
    std::memcpy(trt_host_buffers_map_["input_ids"], prompt.input_ids.data(),
                bytes);
    std::memcpy(trt_host_buffers_map_["attention_mask"],
                prompt.attention_mask.data(), bytes);
  } else {
    cuda_check(cudaMemcpyAsync(trt_input_buffers_map_["input_ids"],
                               prompt.input_ids.data(), bytes,
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_ids to device");
    cuda_check(cudaMemcpyAsync(trt_input_buffers_map_["attention_mask"],
                               prompt.attention_mask.data(), bytes,
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy attention_mask to device");
  }
}

cv::Mat SAM3::instance_segmentation(const cv::Mat &input_image,
                                    const SAM3Prompt &prompt) {
  if (input_image.empty()) {
    throw std::runtime_error("instance_segmentation: received empty image.");
  }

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

  // Save prompt in trt input buffers
  set_prompt(prompt);

  // Run inference
  trt_ctx_->enqueueV3(sam3_stream_);
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  // Postprocess output: uint8 label map (ids 1..SAM3_NUM_MASKS), lowest mask
  // index wins per pixel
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
  postprocess_instance_segmentation<<<grid, block, 0, sam3_stream_>>>(
      label_map_device,
      static_cast<const float *>(trt_output_buffers_map_["pred_masks"]),
      static_cast<const float *>(trt_output_buffers_map_["pred_logits"]),
      static_cast<const float *>(trt_output_buffers_map_["presence_logits"]), W,
      H, BATCH_IDX, score_threshold_, mask_threshold_);

  cv::Mat label_map_cv(H, W, CV_8UC1);
  cuda_check(cudaMemcpyAsync(label_map_cv.data, label_map_device, label_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy label_map_device -> host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync get_instance_masks");
  cudaFree(label_map_device);
  cv::resize(label_map_cv, label_map_cv,
             cv::Size(input_image.cols, input_image.rows), 0, 0,
             cv::INTER_NEAREST);
  return label_map_cv;
}

cv::Mat SAM3::semantic_segmentation(const cv::Mat &input_image,
                                    const SAM3Prompt &prompt) {
  if (input_image.empty()) {
    throw std::runtime_error("semantic_segmentation: received empty image.");
  }

  // Copy image data to pinned_image_host_ptr_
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

  // Preprocess image and save result in trt_input_map_["pixel_values"]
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

  // Save prompt in trt input buffers
  set_prompt(prompt);

  // Run inference
  trt_ctx_->enqueueV3(sam3_stream_);
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  // Postprocess output
  const int W = input_image.cols;
  const int H = input_image.rows;
  const size_t out_bytes = static_cast<size_t>(W) * static_cast<size_t>(H);

  uint8_t *semantic_gpu = nullptr;
  cuda_check(cudaMalloc(&semantic_gpu, out_bytes),
             "cudaMalloc semantic output");

  dim3 block(16, 16, 1);
  dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
  postprocess_semantic_segmentation<<<grid, block, 0, sam3_stream_>>>(
      semantic_gpu,
      static_cast<const float *>(trt_output_buffers_map_["semantic_seg"]), W, H,
      SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT, mask_threshold_);
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync semantic kernel");

  cv::Mat result(H, W, CV_8UC1);
  cuda_check(cudaMemcpyAsync(result.data, semantic_gpu, out_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy semantic to host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync memcpy");
  cuda_check(cudaFree(semantic_gpu), "cudaFree semantic output");

  return result.clone();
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

void SAM3::allocate_io_buffers_() {
  int nb_io = trt_engine_->getNbIOTensors();

  // Allocate buffers for each input and output tensor
  for (int io_idx = 0; io_idx <= nb_io - 1; io_idx++) {
    const char *name = trt_engine_->getIOTensorName(io_idx);
    nvinfer1::TensorIOMode mode = trt_engine_->getTensorIOMode(name);

    // Compute size based on dtype and dims
    nvinfer1::Dims dims = trt_engine_->getTensorShape(name);
    nvinfer1::DataType dtype = trt_engine_->getTensorDataType(name);
    size_t nbytes = NV_DTYPE_TO_SIZE.at(dtype);
    for (int idx = 0; idx < dims.nbDims; idx++) {
      nbytes *= std::max(1, (int)dims.d[idx]);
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
