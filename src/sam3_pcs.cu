#include "sam3_pcs.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>

class SAM3PCS::ImageEncoder : public SAM3 {
public:
  ImageEncoder(const std::string &path, const SAM3 *decoder)
      : SAM3(path, decoder) {}

  void run(const cv::Mat &rgb) {
    preprocess_input_image_(rgb);
    if (!trt_ctx_->enqueueV3(sam3_stream_))
      throw std::runtime_error("Image encoder execution failed");
    cuda_check(cudaStreamSynchronize(sam3_stream_), "sync image encoder");
  }
};

SAM3PCS::SAM3PCS(const std::string &engine_path, float score_threshold,
                 float mask_threshold, const std::string &encoder_path)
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
  if (encoder_path.empty()) {
    require("pixel_values", Type::kFLOAT,
            {1, 3, SAM3_INPUT_HEIGHT, SAM3_INPUT_WIDTH});
  } else {
    require("feature0", Type::kFLOAT, {1, 256, 288, 288});
    require("feature1", Type::kFLOAT, {1, 256, 144, 144});
    require("feature2", Type::kFLOAT, {1, 256, 72, 72});
    require("position", Type::kFLOAT, {1, 256, 72, 72});
    encoder_ = std::make_unique<ImageEncoder>(encoder_path, this);
  }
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
  cached_prompt_.reset(); // Invalidate both inputs until both copies succeed.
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

void SAM3PCS::prepare_image(const cv::Mat &input) {
  if (encoder_)
    encoder_->run(input);
  else
    preprocess_input_image_(input);
}

void SAM3PCS::predict(const SAM3Prompt &prompt) {
  set_prompt(prompt);
  if (!trt_ctx_->enqueueV3(sam3_stream_))
    throw std::runtime_error("PCS TensorRT execution failed");
}

std::vector<SAM3Instance> SAM3PCS::extract(cv::Size size, float threshold) {
  std::array<float, SAM3_NUM_MASKS> logits;
  float presence;
  auto download = [this](void *dst, const char *name, size_t bytes) {
    cuda_check(cudaMemcpyAsync(dst, trt_output_buffers_map_.at(name), bytes,
                               cudaMemcpyDeviceToHost, sam3_stream_),
               name);
  };
  download(logits.data(), "pred_logits", sizeof(logits));
  download(&presence, "presence_logits", sizeof(presence));
  cuda_check(cudaStreamSynchronize(sam3_stream_), "read PCS scores");

  // Reuse one binary image across all accepted queries. Only the tight crop
  // crosses to the host, even for overlapping 4K masks.
  std::vector<SAM3Instance> result;
  std::unique_ptr<uint8_t, decltype(&cudaFree)> scratch(nullptr, cudaFree);
  auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
  const float presence_score = sigmoid(presence);
  const auto *masks =
      static_cast<float *>(trt_output_buffers_map_.at("pred_masks"));
  for (size_t i = 0; i < logits.size(); ++i) {
    float score = sigmoid(logits[i]) * presence_score;
    if (score <= threshold)
      continue;
    int bounds[] = {size.width, size.height, -1, -1};
    if (!scratch) {
      uint8_t *ptr;
      cuda_check(cudaMalloc(&ptr, sizeof(bounds) + size.area()),
                 "allocate crop buffer");
      scratch.reset(ptr);
    }
    auto *device_bounds = reinterpret_cast<int *>(scratch.get());
    auto *pixels = scratch.get() + sizeof(bounds);
    cuda_check(cudaMemcpyAsync(device_bounds, bounds, sizeof(bounds),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "reset crop bounds");
    const dim3 block(32, 8),
        grid((size.width + 31) / 32, (size.height + 7) / 8);
    postprocess_crop<<<grid, block, 0, sam3_stream_>>>(
        pixels, device_bounds,
        masks + i * SAM3_OUTMASK_WIDTH * SAM3_OUTMASK_HEIGHT, size.width,
        size.height, mask_threshold_);
    cuda_check(cudaMemcpyAsync(bounds, device_bounds, sizeof(bounds),
                               cudaMemcpyDeviceToHost, sam3_stream_),
               "read crop bounds");
    cuda_check(cudaStreamSynchronize(sam3_stream_), "sync crop bounds");
    result.push_back({{}, {}, score});
    if (bounds[2] < 0)
      continue;
    auto &item = result.back();
    item.bbox = cv::Rect(bounds[0], bounds[1], bounds[2] - bounds[0] + 1,
                         bounds[3] - bounds[1] + 1);
    item.mask.create(item.bbox.size(), CV_8UC1);
    const auto *src = pixels + item.bbox.y * size.width + item.bbox.x;
    cuda_check(cudaMemcpy2DAsync(item.mask.data, item.mask.step, src,
                                 size.width, item.bbox.width, item.bbox.height,
                                 cudaMemcpyDeviceToHost, sam3_stream_),
               "read PCS crop");
  }
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync PCS crops");
  return result;
}

std::vector<SAM3Instance> SAM3PCS::instances(const cv::Mat &input,
                                             const SAM3Prompt &prompt,
                                             std::optional<float> threshold) {
  prepare_image(input);
  predict(prompt);
  return extract(input.size(), threshold.value_or(score_threshold_));
}

std::vector<std::vector<SAM3Instance>>
SAM3PCS::instances_many(const cv::Mat &input,
                        const std::vector<SAM3Prompt> &prompts,
                        std::optional<float> threshold) {
  std::vector<std::vector<SAM3Instance>> results;
  if (prompts.empty())
    return results;
  prepare_image(input);
  for (const auto &prompt : prompts) {
    predict(prompt);
    results.push_back(
        extract(input.size(), threshold.value_or(score_threshold_)));
  }
  return results;
}

std::pair<cv::Mat, int> SAM3PCS::segment(const cv::Mat &input,
                                         const SAM3Prompt &prompt,
                                         std::optional<float> threshold) {
  auto items = instances(input, prompt, threshold);
  cv::Mat foreground = cv::Mat::zeros(input.size(), CV_8UC1);
  for (const auto &item : items)
    if (!item.mask.empty())
      cv::bitwise_or(foreground(item.bbox), item.mask, foreground(item.bbox));
  return {foreground, static_cast<int>(items.size())};
}

cv::Mat SAM3PCS::instance_segmentation(const cv::Mat &input_image,
                                       const SAM3Prompt &prompt) {
  prepare_image(input_image);
  predict(prompt);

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
  prepare_image(input_image);
  predict(prompt);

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
