#include "sam3_tracker_box.cuh"

#include <sstream>

namespace {

std::pair<float, float> scale_xy(size_t image_width, size_t image_height) {
  if (image_width == 0 || image_height == 0) {
    throw std::invalid_argument("image width and height must be positive");
  }
  return {
      static_cast<float>(SAM3_INPUT_WIDTH) / static_cast<float>(image_width),
      static_cast<float>(SAM3_INPUT_HEIGHT) / static_cast<float>(image_height)};
}

void append_box_xyxy(std::vector<float> &out,
                     const std::vector<float> &box_xyxy, float sx, float sy) {
  if (box_xyxy.size() != 4) {
    throw std::invalid_argument(
        "Box vector must have exactly 4 values: [x1,y1,x2,y2]");
  }
  out.push_back(box_xyxy[0] * sx);
  out.push_back(box_xyxy[1] * sy);
  out.push_back(box_xyxy[2] * sx);
  out.push_back(box_xyxy[3] * sy);
}

void append_rect_xyxy(std::vector<float> &out, const cv::Rect &roi, float sx,
                      float sy) {
  const float x1 = static_cast<float>(roi.x);
  const float y1 = static_cast<float>(roi.y);
  const float x2 = static_cast<float>(roi.x + roi.width);
  const float y2 = static_cast<float>(roi.y + roi.height);
  out.push_back(x1 * sx);
  out.push_back(y1 * sy);
  out.push_back(x2 * sx);
  out.push_back(y2 * sy);
}

} // namespace

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const cv::Rect &box_roi,
                                         const cv::Size &image_size)
    : boxes_n_(1) {
  const auto [sx, sy] = scale_xy(static_cast<size_t>(image_size.width),
                                 static_cast<size_t>(image_size.height));
  boxes_.reserve(4);
  append_rect_xyxy(boxes_, box_roi, sx, sy);
}

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const std::vector<float> &box_xyxy,
                                         size_t image_width,
                                         size_t image_height)
    : boxes_n_(1) {
  const auto [sx, sy] = scale_xy(image_width, image_height);
  boxes_.reserve(4);
  append_box_xyxy(boxes_, box_xyxy, sx, sy);
}

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const std::vector<cv::Rect> &box_rois,
                                         const cv::Size &image_size)
    : boxes_n_(box_rois.size()) {
  if (box_rois.empty()) {
    throw std::invalid_argument("box_rois must not be empty");
  }
  const auto [sx, sy] = scale_xy(static_cast<size_t>(image_size.width),
                                 static_cast<size_t>(image_size.height));
  boxes_.reserve(box_rois.size() * 4);
  for (const auto &r : box_rois) {
    append_rect_xyxy(boxes_, r, sx, sy);
  }
}

SAM3TrackerBoxInput::SAM3TrackerBoxInput(
    const std::vector<std::vector<float>> &boxes_xyxy, size_t image_width,
    size_t image_height)
    : boxes_n_(boxes_xyxy.size()) {
  if (boxes_xyxy.empty()) {
    throw std::invalid_argument("boxes_xyxy must not be empty");
  }
  const auto [sx, sy] = scale_xy(image_width, image_height);
  boxes_.reserve(boxes_xyxy.size() * 4);
  for (const auto &b : boxes_xyxy) {
    append_box_xyxy(boxes_, b, sx, sy);
  }
}

SAM3TrackerBox::SAM3TrackerBox(const std::string &engine_path,
                               float mask_threshold)
    : SAM3TrackerBase(engine_path, mask_threshold) {}

void SAM3TrackerBox::set_tracker_input_(const SAM3TrackerBoxInput &box_input) {
  auto dims_it = trt_input_dims_map_.find("input_boxes");
  auto buf_it = trt_input_buffers_map_.find("input_boxes");
  if (dims_it == trt_input_dims_map_.end() || buf_it == trt_input_buffers_map_.end() ||
      buf_it->second == nullptr) {
    std::ostringstream oss;
    oss << "Engine missing required input tensor 'input_boxes'. Available inputs: ";
    bool first = true;
    for (const auto &kv : trt_input_buffers_map_) {
      if (!first)
        oss << ", ";
      oss << kv.first;
      first = false;
    }
    throw std::runtime_error(oss.str());
  }

  nvinfer1::Dims input_boxes_dims = dims_it->second;
  for (int i = 0; i < input_boxes_dims.nbDims; ++i) {
    if (input_boxes_dims.d[i] < 0) {
      input_boxes_dims.d[i] = 1;
    }
  }
  if (input_boxes_dims.nbDims < 2) {
    throw std::runtime_error("input_boxes rank must be at least 2");
  }
  input_boxes_dims.d[input_boxes_dims.nbDims - 2] = static_cast<int>(box_input.n());
  if (!trt_ctx_->setInputShape("input_boxes", input_boxes_dims)) {
    throw std::runtime_error("Failed to set input shape for input_boxes");
  }
  dims_it->second = input_boxes_dims;

  if (is_zerocopy_) {
    std::memcpy(trt_host_buffers_map_["input_boxes"], box_input.boxes_data(),
                box_input.boxes_bytes());
  } else {
    cuda_check(cudaMemcpyAsync(buf_it->second, box_input.boxes_data(), box_input.boxes_bytes(),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_boxes to device");
  }
}

cv::Mat
SAM3TrackerBox::interactive_segmentation(const cv::Mat &input_image,
                                         const SAM3TrackerBoxInput &box_input) {
  if (box_input.n() > SAM3_TRACKER_MAX_OBJECTS)
    throw std::invalid_argument("Too many boxes. Limit is " +
                                std::to_string(SAM3_TRACKER_MAX_OBJECTS));
  preprocess_input_image_(input_image);
  set_tracker_input_(box_input);
  return inference(input_image, box_input.n());
}
