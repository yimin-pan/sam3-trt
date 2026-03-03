#include "segment_anything_3/sam3.cuh"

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
  setup_color_palette_();
}

SAM3::~SAM3() {
  unpin_opencv_matrices_();
  if (is_zerocopy_) {
    for (void *p : io_host_buffers_) {
      if (p)
        cudaFreeHost(p);
    }
  } else {
    for (void *p : input_gpu_) {
      if (p)
        cudaFree(p);
    }
    for (void *p : output_gpu_) {
      if (p)
        cudaFree(p);
    }
  }
}

void SAM3::ensure_opencv_buffers_(int height, int width) {
  if (!input_image_.empty() && input_image_.rows == height &&
      input_image_.cols == width) {
    return;
  }
  unpin_opencv_matrices_();
  pin_opencv_matrices_(height, width);
}

void SAM3::unpin_opencv_matrices_() {
  if (input_image_.empty())
    return;
  cuda_check(cudaHostUnregister(input_image_.data),
             "unregistering pinned input Mat");
  input_image_.release();
  if (is_zerocopy_)
    cuda_check(cudaHostUnregister(vis_image_.data),
               "unregistering pinned vis Mat");
  vis_image_.release();
  if (!is_zerocopy_) {
    if (opencv_input_) {
      cuda_check(cudaFree(opencv_input_), "freeing dGPU opencv input");
      opencv_input_ = nullptr;
    }
    if (vis_image_gpu_) {
      cuda_check(cudaFree(vis_image_gpu_), "freeing dGPU vis buffer");
      vis_image_gpu_ = nullptr;
    }
  }
  input_ptr_ = nullptr;
}

void SAM3::pin_opencv_matrices_(int height, int width) {
  input_image_ = cv::Mat(height, width, CV_8UC3);
  vis_image_ = cv::Mat(height, width, CV_8UC3);
  opencv_inbytes_ = input_image_.total() * input_image_.elemSize();
  cuda_check(cudaHostRegister(input_image_.data, opencv_inbytes_,
                              cudaHostRegisterDefault),
             " pinning opencv input Mat on host");
  if (is_zerocopy_) {
    cuda_check(cudaHostRegister(vis_image_.data, opencv_inbytes_,
                                cudaHostRegisterDefault),
               " pinning opencv result Mat on host");
    cuda_check(cudaHostGetDevicePointer(&input_ptr_, input_image_.data, 0),
               " getting GPU pointer for input Mat");
    cuda_check(cudaHostGetDevicePointer(&vis_image_gpu_, vis_image_.data, 0),
               " getting GPU pointer for result Mat");
  } else {
    cuda_check(cudaMalloc(&opencv_input_, opencv_inbytes_),
               " allocating opencv input memory on a dGPU system");
    cuda_check(cudaMalloc((void **)&vis_image_gpu_, opencv_inbytes_),
               " allocating result memory on a dGPU system");
    cudaMemset(opencv_input_, 0, opencv_inbytes_);
    cudaMemset((void *)vis_image_gpu_, 0, opencv_inbytes_);
  }
}

std::vector<cv::Mat>
SAM3::instance_segmentation(const cv::Mat &input_image) {
  std::vector<cv::Mat> masks;
  if (input_image.empty()) {
    std::cerr << "instance_segmentation: received empty image." << std::endl;
    return masks;
  }
  ensure_opencv_buffers_(input_image.rows, input_image.cols);
  if (!input_image_.isContinuous()) {
    std::cout << "input_image_ is not continuous" << std::endl;
    return masks;
  }

  input_image.copyTo(input_image_);
  gsize_.x = (sam3_input_w_ + bsize_.x - 1) / (THREAD_COARSENING_FACTOR * bsize_.x);
  gsize_.y = (sam3_input_h_ + bsize_.y - 1) / (THREAD_COARSENING_FACTOR * bsize_.y);
  if (!is_zerocopy_) {
    cuda_check(cudaMemcpyAsync(opencv_input_, input_image_.data,
                               opencv_inbytes_, cudaMemcpyHostToDevice,
                               sam3_stream_),
               " async memcpy of opencv image");
    input_ptr_ = static_cast<uint8_t *>(opencv_input_);
  }
  pre_process_sam3<<<gsize_, bsize_, 0, sam3_stream_>>>(
      input_ptr_, static_cast<float *>(input_gpu_[0]), input_image_.cols,
      input_image_.rows, input_image_.channels(), sam3_input_w_, sam3_input_h_);
  trt_ctx_->enqueueV3(sam3_stream_);
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  const int W = SAM3_OUTMASK_WIDTH;
  const int H = SAM3_OUTMASK_HEIGHT;
  const int Q = SAM3_NUM_MASKS;
  const size_t hw = static_cast<size_t>(W) * static_cast<size_t>(H);
  const size_t total = hw * static_cast<size_t>(Q);
  const size_t bytes = total * sizeof(uint8_t);
  const size_t counter_elems = static_cast<size_t>(BATCH_SIZE) * static_cast<size_t>(Q);
  const size_t counter_bytes = counter_elems * sizeof(uint32_t);

  uint8_t *binary_masks_device = nullptr;
  uint32_t *counter_device = nullptr;
  cuda_check(cudaMalloc(&binary_masks_device, bytes),
             "cudaMalloc binary_masks_device");
  cuda_check(cudaMemsetAsync(binary_masks_device, 0, bytes, sam3_stream_),
             "memset binary_masks_device");
  cuda_check(cudaMalloc(&counter_device, counter_bytes),
             "cudaMalloc counter_device");
  cuda_check(cudaMemsetAsync(counter_device, 0, counter_bytes, sam3_stream_),
             "memset counter_device");

  dim3 block(16, 16, 1);
  dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y, Q);
  get_binary_masks<<<grid, block, 0, sam3_stream_>>>(
      binary_masks_device, counter_device,
      static_cast<const float *>(output_gpu_[0]),
      static_cast<const float *>(output_gpu_[1]),
      static_cast<const float *>(output_gpu_[2]),
      W, H, BATCH_IDX, score_threshold_, mask_threshold_);

  std::vector<uint8_t> binary_masks_host(total);
  std::vector<uint32_t> counter_host(counter_elems);
  cuda_check(cudaMemcpyAsync(binary_masks_host.data(), binary_masks_device,
                             bytes, cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy binary_masks_device -> host");
  cuda_check(cudaMemcpyAsync(counter_host.data(), counter_device, counter_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy counter_device -> host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync get_instance_masks");
  cudaFree(binary_masks_device);
  cudaFree(counter_device);

  const cv::Size out_size(input_image.cols, input_image.rows);
  masks.reserve(Q);
  for (int mask_idx = 0; mask_idx < Q; ++mask_idx) {
    uint32_t pixel_count = counter_host[static_cast<size_t>(BATCH_IDX) * Q + mask_idx];
    if (pixel_count > 0) {
      uint8_t *ptr = binary_masks_host.data() + static_cast<size_t>(mask_idx) * hw;
      cv::Mat mask(H, W, CV_8UC1, ptr);
      cv::Mat resized_mask;
      cv::resize(mask, resized_mask, out_size, 0, 0, cv::INTER_NEAREST);
      masks.push_back(resized_mask.clone());
    }
  }
  return masks;
}

cv::Mat SAM3::get_visualization_image(bool is_instance_segmentation) {
  if (is_instance_segmentation) {
    dim3 ibsize(8, 8, 8);
    dim3 igsize;
    igsize.x = (input_image_.cols + THREAD_COARSENING_FACTOR * ibsize.x - 1) /
               (THREAD_COARSENING_FACTOR * ibsize.x);
    igsize.y = (input_image_.rows + THREAD_COARSENING_FACTOR * ibsize.y - 1) /
               (THREAD_COARSENING_FACTOR * ibsize.y);
    cuda_check(cudaMemcpyAsync((void *)vis_image_gpu_, (void *)input_ptr_,
                               opencv_inbytes_, cudaMemcpyDeviceToDevice,
                               sam3_stream_),
               " memcpy for result during instance seg visualization");
    for (int mask_idx = 0; mask_idx < SAM3_NUM_MASKS; mask_idx += ibsize.z) {
      draw_instance_seg_mask<<<igsize, ibsize, 0, sam3_stream_>>>(
          input_ptr_, static_cast<float *>(output_gpu_[0]),
          static_cast<float *>(output_gpu_[1]),
          static_cast<float *>(output_gpu_[2]), vis_image_gpu_,
          input_image_.cols, input_image_.rows, input_image_.channels(),
          SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT, BATCH_IDX, mask_idx,
          score_threshold_, mask_threshold_, colpal_gpu_);
    }
  } else {
    dim3 sbsize(16, 16);
    dim3 sgsize;
    sgsize.x = (input_image_.cols + THREAD_COARSENING_FACTOR * sbsize.x - 1) /
               (THREAD_COARSENING_FACTOR * sbsize.x);
    sgsize.y = (input_image_.rows + THREAD_COARSENING_FACTOR * sbsize.y - 1) /
               (THREAD_COARSENING_FACTOR * sbsize.y);
    draw_semantic_seg_mask<<<sgsize, sbsize, 0, sam3_stream_>>>(
        input_ptr_, static_cast<float *>(output_gpu_[3]), vis_image_gpu_,
        input_image_.cols, input_image_.rows, input_image_.channels(),
        SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT, mask_threshold_,
        make_float3(0, 185, 118));
  }

  if (!is_zerocopy_) {
    cuda_check(cudaMemcpyAsync((void *)vis_image_.data, (void *)vis_image_gpu_,
                               opencv_inbytes_, cudaMemcpyDeviceToHost, sam3_stream_),
               " memcpy vis to host");
  }
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync vis");
  return vis_image_.clone();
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
  for (int io_idx = 0; io_idx <= nb_io - 1; io_idx++) {
    const char *name = trt_engine_->getIOTensorName(io_idx);
    nvinfer1::TensorIOMode mode = trt_engine_->getTensorIOMode(name);
    nvinfer1::Dims dims = trt_engine_->getTensorShape(name);
    nvinfer1::DataType dtype = trt_engine_->getTensorDataType(name);
    size_t nbytes = NV_DTYPE_TO_SIZE.at(dtype);
    for (int idx = 0; idx < dims.nbDims; idx++) {
      nbytes *= std::max(1, (int)dims.d[idx]);
    }

    void *host_buf = nullptr;
    void *gpu_buf = nullptr;
    if (is_zerocopy_) {
      cuda_check(cudaHostAlloc(&host_buf, nbytes, cudaHostAllocMapped),
                 " allocating pinned io buffer (zerocopy)");
      std::memset(host_buf, 0, nbytes);
      cuda_check(cudaHostGetDevicePointer(&gpu_buf, host_buf, 0),
                 " device pointer for zerocopy io buffer");
      io_host_buffers_.push_back(host_buf);
    } else {
      cuda_check(cudaMalloc(&gpu_buf, nbytes),
                 " allocating GPU io buffer (dGPU)");
      cudaMemset(gpu_buf, 0, nbytes);
    }
    trt_ctx_->setTensorAddress(name, gpu_buf);

    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      input_gpu_.push_back(gpu_buf);
      if (name == std::string("pixel_values")) {
        sam3_input_w_ = dims.d[3];
        sam3_input_h_ = dims.d[2];
      }
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
      output_gpu_.push_back(gpu_buf);
    }
  }
}

void SAM3::setup_color_palette_() {
  cuda_check(cudaMalloc(&colpal_gpu_, colpal.size() * sizeof(float3)),
             " allocating color palette on GPU");
  cuda_check(cudaMemcpyAsync((void *)colpal_gpu_, (void *)colpal.data(),
                             colpal.size() * sizeof(float3),
                             cudaMemcpyHostToDevice, sam3_stream_),
             " async memcpy for color palette");
  cudaStreamSynchronize(sam3_stream_);
}
