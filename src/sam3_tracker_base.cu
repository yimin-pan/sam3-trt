#include "sam3_tracker_base.cuh"

#include <algorithm>

SAM3TrackerBase::SAM3TrackerBase(const std::string &engine_path,
                                 float mask_threshold)
    : SAM3(engine_path), mask_threshold_(mask_threshold) {}

SAM3TrackerBase::~SAM3TrackerBase() = default;

size_t SAM3TrackerBase::tensor_nbytes_(const std::string &name,
                                       const nvinfer1::Dims &dims,
                                       size_t dtype_bytes) const {
  (void)dims;
  if (name == "input_boxes") {
    return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * 4;
  }
  if (name == "input_points") {
    return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS * 2;
  }
  if (name == "input_labels") {
    return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_TRACKER_MAX_POINTS;
  }
  if (name == "pred_masks") {
    return dtype_bytes * SAM3_TRACKER_MAX_OBJECTS * SAM3_OUTMASK_WIDTH *
           SAM3_OUTMASK_HEIGHT;
  }
  return SAM3::tensor_nbytes_(name, dims, dtype_bytes);
}

cv::Mat SAM3TrackerBase::inference(const cv::Mat &input_image, size_t n_objects) {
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
