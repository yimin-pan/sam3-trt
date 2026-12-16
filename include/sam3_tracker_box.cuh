#pragma once

#include "sam3_tracker_base.cuh"

class SAM3_API SAM3TrackerBoxInput {
public:
  explicit SAM3TrackerBoxInput(const SAM3Rect &box_roi,
                               const SAM3Size &image_size);
  explicit SAM3TrackerBoxInput(const std::vector<float> &box_xyxy,
                               size_t image_width, size_t image_height);
  explicit SAM3TrackerBoxInput(const std::vector<SAM3Rect> &box_rois,
                               const SAM3Size &image_size);
  explicit SAM3TrackerBoxInput(
      const std::vector<std::vector<float>> &boxes_xyxy, size_t image_width,
      size_t image_height);

  [[nodiscard]] size_t n() const noexcept { return boxes_n_; }
  [[nodiscard]] const std::vector<float> &boxes() const { return boxes_; }
  [[nodiscard]] const float *boxes_data() const { return boxes_.data(); }
  [[nodiscard]] size_t boxes_bytes() const { return boxes_.size() * sizeof(float); }

private:
  size_t boxes_n_{0};
  std::vector<float> boxes_;
};

class SAM3_API SAM3TrackerBox : public SAM3TrackerBase {
public:
  SAM3TrackerBox(const std::string &engine_path, float mask_threshold = 0.3f);
  SAM3Mask interactive_segmentation(const SAM3RGBView &input_image,
                                    const SAM3TrackerBoxInput &box_input);

private:
  void set_tracker_input_(const SAM3TrackerBoxInput &box_input);
};
