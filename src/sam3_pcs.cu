#include "sam3_pcs.cuh"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

class SAM3PCS::ImageEncoder : public SAM3 {
public:
  ImageEncoder(const std::string &path, const SAM3 *decoder)
      : SAM3(path, Plan::Encoder, decoder) {}

  void run(const SAM3RGBView &rgb) {
    preprocess_input_image_(rgb);
    if (!trt_ctx_->enqueueV3(sam3_stream_))
      throw std::runtime_error("Image encoder execution failed");
    cuda_check(cudaStreamSynchronize(sam3_stream_), "sync image encoder");
  }
};

SAM3PCS::SAM3PCS(const std::string &engine_path, float score_threshold,
                 float mask_threshold, const std::string &encoder_path)
    : SAM3(engine_path, encoder_path.empty() ? Plan::PCS : Plan::Decoder),
      mask_threshold_(mask_threshold), score_threshold_(score_threshold) {
  if (!encoder_path.empty())
    encoder_ = std::make_unique<ImageEncoder>(encoder_path, this);
}

SAM3PCS::~SAM3PCS() = default;

void SAM3PCS::set_prompt(const SAM3Prompt &prompt) {
  if (cached_prompt_ && cached_prompt_->input_ids == prompt.input_ids &&
      cached_prompt_->attention_mask == prompt.attention_mask)
    return;
  cached_prompt_.reset(); // Invalidate both inputs until both copies succeed.
  constexpr size_t bytes = SAM3Prompt::length * sizeof(int64_t);
  upload_input_("input_ids", prompt.input_ids.data(), bytes);
  upload_input_("attention_mask", prompt.attention_mask.data(), bytes);
  cached_prompt_ = prompt;
}

void SAM3PCS::prepare_image(const SAM3RGBView &input) {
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

std::vector<std::pair<int, float>> SAM3PCS::detections(float threshold) {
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

  std::vector<std::pair<int, float>> accepted;
  auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
  const float presence_score = sigmoid(presence);
  for (int i = 0; i < SAM3_NUM_MASKS; ++i) {
    const float score = sigmoid(logits[i]) * presence_score;
    if (score > threshold)
      accepted.emplace_back(i, score);
  }
  return accepted;
}

std::vector<SAM3Instance> SAM3PCS::extract(SAM3Size size, float threshold) {
  // Reuse one binary image across all accepted queries. Only the tight crop
  // crosses to the host, even for overlapping 4K masks.
  std::vector<SAM3Instance> result;
  std::unique_ptr<uint8_t, decltype(&cudaFree)> scratch(nullptr, cudaFree);
  const auto *masks =
      static_cast<float *>(trt_output_buffers_map_.at("pred_masks"));
  for (const auto &[i, score] : detections(threshold)) {
    int bounds[] = {size.width, size.height, -1, -1};
    if (!scratch) {
      uint8_t *ptr;
      cuda_check(cudaMalloc(&ptr, sizeof(bounds) + static_cast<size_t>(size.width) * size.height),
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
    item.bbox = {bounds[0], bounds[1], bounds[2] - bounds[0] + 1,
                 bounds[3] - bounds[1] + 1};
    item.mask = SAM3Mask({item.bbox.width, item.bbox.height});
    const auto *src = pixels + item.bbox.y * size.width + item.bbox.x;
    cuda_check(cudaMemcpy2DAsync(item.mask.pixels.data(), item.mask.width, src,
                                 size.width, item.bbox.width, item.bbox.height,
                                 cudaMemcpyDeviceToHost, sam3_stream_),
               "read PCS crop");
  }
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync PCS crops");
  return result;
}

std::vector<SAM3Instance> SAM3PCS::instances(const SAM3RGBView &input,
                                             const SAM3Prompt &prompt,
                                             std::optional<float> threshold) {
  prepare_image(input);
  predict(prompt);
  return extract(input.size(), threshold.value_or(score_threshold_));
}

std::vector<std::vector<SAM3Instance>>
SAM3PCS::instances_many(const SAM3RGBView &input,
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

std::pair<SAM3Mask, int> SAM3PCS::segment(const SAM3RGBView &input,
                                          const SAM3Prompt &prompt,
                                          std::optional<float> threshold) {
  prepare_image(input);
  predict(prompt);
  SAM3Queries queries{};
  for (const auto &item : detections(threshold.value_or(score_threshold_)))
    queries.ids[queries.count++] = item.first;
  if (!queries.count)
    return {SAM3Mask(input.size()), 0};

  SAM3Mask mask(input.size());
  uint8_t *pixels;
  cuda_check(cudaMalloc(&pixels, mask.pixels.size()), "allocate union mask");
  std::unique_ptr<uint8_t, decltype(&cudaFree)> buffer(pixels, cudaFree);
  const dim3 block(32, 8),
      grid((input.width + 31) / 32, (input.height + 7) / 8);
  postprocess_union<<<grid, block, 0, sam3_stream_>>>(
      pixels, static_cast<float *>(trt_output_buffers_map_.at("pred_masks")),
      queries, input.width, input.height, mask_threshold_);
  cuda_check(cudaMemcpyAsync(mask.pixels.data(), pixels, mask.pixels.size(),
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "read union mask");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync union mask");
  return {std::move(mask), queries.count};
}

SAM3Mask SAM3PCS::instance_segmentation(const SAM3RGBView &input_image,
                                        const SAM3Prompt &prompt) {
  prepare_image(input_image);
  predict(prompt);

  // Postprocess output: uint8 label map (ids 1..SAM3_NUM_MASKS)
  const int W = input_image.width;
  const int H = input_image.height;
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
  SAM3Mask labels(input_image.size());
  cuda_check(cudaMemcpyAsync(labels.pixels.data(), label_map_device,
                             label_bytes, cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy label_map_device -> host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync get_instance_masks");
  cudaFree(label_map_device);
  return labels;
}

SAM3Mask SAM3PCS::semantic_segmentation(const SAM3RGBView &input_image,
                                        const SAM3Prompt &prompt) {
  if (!trt_output_buffers_map_.count("semantic_seg"))
    throw std::runtime_error("This PCS plan has no semantic_seg output");
  prepare_image(input_image);
  predict(prompt);

  // Postprocess output: uint8 semantic map (0 or 255)
  const int W = input_image.width;
  const int H = input_image.height;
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
  SAM3Mask mask(input_image.size());
  cuda_check(cudaMemcpyAsync(mask.pixels.data(), semantic_gpu, out_bytes,
                             cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy semantic to host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync memcpy");
  cuda_check(cudaFree(semantic_gpu), "cudaFree semantic output");
  return mask;
}
