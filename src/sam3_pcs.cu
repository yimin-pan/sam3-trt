#include "sam3_pcs.cuh"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>

SAM3PCS::SAM3PCS(const std::string &engine_path, float score_threshold,
                 float mask_threshold)
    : SAM3(engine_path), mask_threshold_(mask_threshold),
      score_threshold_(score_threshold) {
  // The CUDA kernels and token copies use fixed sizes and element types.
  auto require = [this](const char *name, nvinfer1::DataType type,
                        std::initializer_list<int> shape) {
    const auto dims = trt_engine_->getTensorShape(name);
    if (dims.nbDims != static_cast<int>(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), dims.d) ||
        trt_engine_->getTensorDataType(name) != type)
      throw std::runtime_error(std::string("Incompatible PCS tensor: ") + name);
  };
  using Type = nvinfer1::DataType;
  require("pixel_values", Type::kFLOAT, {1, 3, SAM3_INPUT_HEIGHT, SAM3_INPUT_WIDTH});
  require("input_ids", Type::kINT64, {1, SAM3Prompt::length});
  require("attention_mask", Type::kINT64, {1, SAM3Prompt::length});
  require("pred_logits", Type::kFLOAT, {1, SAM3_NUM_MASKS});
  require("presence_logits", Type::kFLOAT, {1, 1});
  require("pred_masks", Type::kFLOAT,
          {1, SAM3_NUM_MASKS, SAM3_OUTMASK_HEIGHT, SAM3_OUTMASK_WIDTH});
  if (trt_output_buffers_map_.count("semantic_seg"))
    require("semantic_seg", Type::kFLOAT,
            {1, 1, SAM3_OUTMASK_HEIGHT, SAM3_OUTMASK_WIDTH});
}

SAM3PCS::~SAM3PCS() = default;

void SAM3PCS::set_prompt(const SAM3Prompt &prompt) {
  if (cached_prompt_ && cached_prompt_->input_ids == prompt.input_ids &&
      cached_prompt_->attention_mask == prompt.attention_mask)
    return;
  cached_prompt_.reset();  // Invalidate both inputs until both copies succeed.
  constexpr size_t bytes = SAM3Prompt::length * sizeof(int64_t);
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
  cached_prompt_ = prompt;
}

cv::Mat SAM3PCS::instance_segmentation(const cv::Mat &input_image,
                                       const SAM3Prompt &prompt) {
  if (input_image.empty()) {
    throw std::runtime_error("instance_segmentation: received empty image.");
  }

  // Prepare input
  set_prompt(prompt);
  preprocess_input_image_(input_image);

  // Run inference
  if (!trt_ctx_->enqueueV3(sam3_stream_))
    throw std::runtime_error("PCS TensorRT execution failed");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  // Postprocess output: uint8 label map (ids 1..SAM3_NUM_MASKS)
  const int W = input_image.cols;
  const int H = input_image.rows;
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
      H, SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT, score_threshold_,
      mask_threshold_);

  // Copy output to host and return
  cv::Mat label_map_cv(H, W, CV_8UC1);
  cuda_check(cudaMemcpyAsync(label_map_cv.data, label_map_device, label_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy label_map_device -> host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync get_instance_masks");
  cudaFree(label_map_device);
  return label_map_cv;
}

cv::Mat SAM3PCS::semantic_segmentation(const cv::Mat &input_image,
                                       const SAM3Prompt &prompt) {
  if (!trt_output_buffers_map_.count("semantic_seg"))
    throw std::runtime_error("This PCS plan has no semantic_seg output");
  if (input_image.empty()) {
    throw std::runtime_error("semantic_segmentation: received empty image.");
  }

  // Prepare input
  set_prompt(prompt);
  preprocess_input_image_(input_image);

  // Run inference
  if (!trt_ctx_->enqueueV3(sam3_stream_))
    throw std::runtime_error("PCS TensorRT execution failed");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

  // Postprocess output: uint8 semantic map (0 or 255)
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

  // Copy output to host and return
  cv::Mat mask_cv(H, W, CV_8UC1);
  cuda_check(cudaMemcpyAsync(mask_cv.data, semantic_gpu, out_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy semantic to host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync memcpy");
  cuda_check(cudaFree(semantic_gpu), "cudaFree semantic output");
  return mask_cv;
}
