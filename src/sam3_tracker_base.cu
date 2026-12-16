#include "sam3_tracker_base.cuh"

SAM3TrackerBase::SAM3TrackerBase(const std::string &engine_path,
                                 float mask_threshold)
    : SAM3TrackerBase(engine_path, mask_threshold, Plan::Generic) {}

SAM3TrackerBase::SAM3TrackerBase(const std::string &engine_path,
                                 float mask_threshold, Plan plan)
    : SAM3(engine_path, plan), mask_threshold_(mask_threshold) {}

SAM3TrackerBase::~SAM3TrackerBase() = default;

SAM3Mask SAM3TrackerBase::inference(const SAM3RGBView &input_image,
                                    size_t n_objects) {
  if (n_objects == 0 || n_objects > SAM3_TRACKER_MAX_OBJECTS) {
    throw std::runtime_error(
        std::string("interactive_segmentation: object count n must be in 1..") +
        std::to_string(SAM3_TRACKER_MAX_OBJECTS));
  }

  if (!trt_ctx_->enqueueV3(sam3_stream_))
    throw std::runtime_error("Tracker TensorRT execution failed");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync after enqueue");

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
  auto *logits = static_cast<const float *>(trt_output_buffers_map_.at("pred_masks"));
  if (trt_input_buffers_map_.count("prior")) {
    // Single-mask decoder has no IoU head. Return a 0/255 foreground mask.
    postprocess_semantic_segmentation<<<grid, block, 0, sam3_stream_>>>(
        label_map_device, logits, W, H, SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT,
        mask_threshold_);
  } else {
    postprocess_interactive_segmentation<<<grid, block, 0, sam3_stream_>>>(
        label_map_device, logits,
        static_cast<const float *>(trt_output_buffers_map_.at("iou_scores")), W, H,
        SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT, static_cast<int>(n_objects),
        SAM3_TRACKER_NUM_MASK, mask_threshold_);
  }

  SAM3Mask labels(input_image.size());
  cuda_check(cudaMemcpyAsync(labels.pixels.data(), label_map_device,
                             label_bytes, cudaMemcpyDeviceToHost, sam3_stream_),
             "memcpy label_map_device -> host");
  cuda_check(cudaStreamSynchronize(sam3_stream_), "sync interactive masks");
  cudaFree(label_map_device);
  return labels;
}
