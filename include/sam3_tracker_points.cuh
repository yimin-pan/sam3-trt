#pragma once

#include "sam3_tracker_base.cuh"

class SAM3_API SAM3TrackerPointsInput {
public:
  explicit SAM3TrackerPointsInput(const SAM3Point &point_xy,
                                  const SAM3Size &image_size,
                                  int64_t label = 1);
  explicit SAM3TrackerPointsInput(const std::vector<float> &point_xy,
                                  size_t image_width, size_t image_height,
                                  int64_t label = 1);
  SAM3TrackerPointsInput(const std::vector<SAM3Point> &points_xy,
                         const std::vector<int64_t> &labels,
                         const SAM3Size &image_size);
  SAM3TrackerPointsInput(const std::vector<std::vector<float>> &points_xy,
                         const std::vector<int64_t> &labels, size_t image_width,
                         size_t image_height);
  SAM3TrackerPointsInput(
      const std::vector<std::vector<SAM3Point>> &points_per_object,
      const std::vector<std::vector<int64_t>> &labels_per_object,
      const SAM3Size &image_size);

  [[nodiscard]] size_t n() const noexcept { return points_n_; }
  [[nodiscard]] size_t m() const noexcept { return points_m_; }
  [[nodiscard]] const std::vector<float> &points() const { return points_; }
  [[nodiscard]] const std::vector<int64_t> &labels() const { return labels_; }
  [[nodiscard]] const float *points_data() const { return points_.data(); }
  [[nodiscard]] const int64_t *labels_data() const { return labels_.data(); }
  [[nodiscard]] size_t points_bytes() const {
    return points_.size() * sizeof(float);
  }
  [[nodiscard]] size_t labels_bytes() const {
    return labels_.size() * sizeof(int64_t);
  }

private:
  SAM3TrackerPointsInput(size_t n_points_objects, size_t points_per_object,
                         std::vector<float> points, std::vector<int64_t> labels);

  size_t points_n_{0};
  size_t points_m_{0};
  std::vector<float> points_;
  std::vector<int64_t> labels_;
};

class SAM3_API SAM3TrackerPoints : public SAM3TrackerBase {
public:
  SAM3TrackerPoints(const std::string &engine_path, float mask_threshold = 0.3f);
  [[nodiscard]] bool is_refinement() const;
  // A refinement plan accepts one object, optional binary prior, and 128 clicks.
  // Regular point plans still return a label map for up to 32 objects.
  SAM3Mask interactive_segmentation(const SAM3RGBView &input_image,
                                    const SAM3TrackerPointsInput &points_input,
                                    const SAM3MaskView &prior = {});

private:
  void set_tracker_input_(const SAM3TrackerPointsInput &points_input);
};
