#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

// Boxes in contiguous row-major float32 buffer [N, 4] (xyxy) in SAM3 input
// pixel space: x scaled by SAM3_INPUT_WIDTH/image_width, y by
// SAM3_INPUT_HEIGHT/image_height.
class SAM3TrackerBoxInput {
public:
  /** N==0, no boxes (use with points-only prompts). */
  SAM3TrackerBoxInput() : N(0) {}

  explicit SAM3TrackerBoxInput(const cv::Rect &box_roi,
                               const cv::Size &image_size);
  explicit SAM3TrackerBoxInput(const std::vector<float> &box_xyxy,
                               size_t image_width, size_t image_height);
  explicit SAM3TrackerBoxInput(const std::vector<cv::Rect> &box_rois,
                               const cv::Size &image_size);
  explicit SAM3TrackerBoxInput(
      const std::vector<std::vector<float>> &boxes_xyxy, size_t image_width,
      size_t image_height);
  const size_t N;

  [[nodiscard]] const std::vector<float> &boxes() const { return boxes_; }
  [[nodiscard]] const float *data() const { return boxes_.data(); }
  [[nodiscard]] size_t bytes() const { return boxes_.size() * sizeof(float); }

private:
  std::vector<float> boxes_;
};

// Points and labels in contiguous buffers (SAM3 input–scaled coordinates):
// - points float32 [N, M, 2]
// - labels int64   [N, M]
class SAM3TrackerPointsInput {
public:
  /** N==0, M==0 (use with box-only prompts). */
  SAM3TrackerPointsInput() : N(0), M(0) {}

  explicit SAM3TrackerPointsInput(const cv::Point2f &point_xy,
                                  const cv::Size &image_size,
                                  int64_t label = 1);
  explicit SAM3TrackerPointsInput(const std::vector<float> &point_xy,
                                  size_t image_width, size_t image_height,
                                  int64_t label = 1);
  SAM3TrackerPointsInput(const std::vector<cv::Point2f> &points_xy,
                         const std::vector<int64_t> &labels,
                         const cv::Size &image_size);
  SAM3TrackerPointsInput(const std::vector<std::vector<float>> &points_xy,
                         const std::vector<int64_t> &labels, size_t image_width,
                         size_t image_height);
  /** N objects; row i has variable length, padded to common M (repeats last point). */
  SAM3TrackerPointsInput(const std::vector<std::vector<cv::Point2f>> &points_per_object,
                         const std::vector<std::vector<int64_t>> &labels_per_object,
                         const cv::Size &image_size);
  const size_t N;
  const size_t M;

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
  std::vector<float> points_;
  std::vector<int64_t> labels_;
};

/** Polymorphic bundle for SAM3Tracker::interactive_segmentation (boxes only, points only, or both with same N). */
class SAM3TrackerInteractiveSpec {
public:
  virtual ~SAM3TrackerInteractiveSpec() = default;
  virtual const SAM3TrackerBoxInput &boxes() const noexcept = 0;
  virtual const SAM3TrackerPointsInput &points() const noexcept = 0;
};

class SAM3TrackerInteractiveBoxesOnly final : public SAM3TrackerInteractiveSpec {
public:
  explicit SAM3TrackerInteractiveBoxesOnly(const SAM3TrackerBoxInput &b) : b_(b) {}
  const SAM3TrackerBoxInput &boxes() const noexcept override { return b_; }
  const SAM3TrackerPointsInput &points() const noexcept override { return no_points_; }

private:
  const SAM3TrackerBoxInput &b_;
  SAM3TrackerPointsInput no_points_{};
};

class SAM3TrackerInteractivePointsOnly final : public SAM3TrackerInteractiveSpec {
public:
  explicit SAM3TrackerInteractivePointsOnly(const SAM3TrackerPointsInput &p) : p_(p) {}
  const SAM3TrackerBoxInput &boxes() const noexcept override { return no_boxes_; }
  const SAM3TrackerPointsInput &points() const noexcept override { return p_; }

private:
  SAM3TrackerBoxInput no_boxes_{};
  const SAM3TrackerPointsInput &p_;
};

class SAM3TrackerInteractiveBoxAndPoints final : public SAM3TrackerInteractiveSpec {
public:
  SAM3TrackerInteractiveBoxAndPoints(const SAM3TrackerBoxInput &b,
                                     const SAM3TrackerPointsInput &p)
      : b_(b), p_(p) {}
  const SAM3TrackerBoxInput &boxes() const noexcept override { return b_; }
  const SAM3TrackerPointsInput &points() const noexcept override { return p_; }

private:
  const SAM3TrackerBoxInput &b_;
  const SAM3TrackerPointsInput &p_;
};
