#include "sam3_tracker_box.cuh"

namespace {

std::pair<float, float> scale_xy(size_t image_width, size_t image_height) {
  if (!image_width || !image_height || image_width > INT_MAX ||
      image_height > INT_MAX) {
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

void append_rect_xyxy(std::vector<float> &out, const SAM3Rect &roi, float sx,
                      float sy) {
  const float x1 = static_cast<float>(roi.x);
  const float y1 = static_cast<float>(roi.y);
  const float x2 = x1 + roi.width;
  const float y2 = y1 + roi.height;
  out.push_back(x1 * sx);
  out.push_back(y1 * sy);
  out.push_back(x2 * sx);
  out.push_back(y2 * sy);
}

} // namespace

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const SAM3Rect &box_roi,
                                         const SAM3Size &image_size)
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

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const std::vector<SAM3Rect> &box_rois,
                                         const SAM3Size &image_size)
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
    : SAM3TrackerBase(engine_path, mask_threshold, Plan::Boxes) {}

void SAM3TrackerBox::set_tracker_input_(const SAM3TrackerBoxInput &box_input) {
  auto dims = trt_input_dims_map_.at("input_boxes");
  dims.d[1] = static_cast<int>(box_input.n());
  if (!trt_ctx_->setInputShape("input_boxes", dims))
    throw std::runtime_error("Failed to set input shape for input_boxes");
  upload_input_("input_boxes", box_input.boxes_data(), box_input.boxes_bytes());
}

SAM3Mask
SAM3TrackerBox::interactive_segmentation(const SAM3RGBView &input_image,
                                         const SAM3TrackerBoxInput &box_input) {
  if (box_input.n() > SAM3_TRACKER_MAX_OBJECTS)
    throw std::invalid_argument("Too many boxes. Limit is " +
                                std::to_string(SAM3_TRACKER_MAX_OBJECTS));
  preprocess_input_image_(input_image);
  set_tracker_input_(box_input);
  return inference(input_image, box_input.n());
}
