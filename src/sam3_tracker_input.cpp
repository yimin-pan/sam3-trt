#include "sam3_tracker_input.h"

#include <algorithm>
#include <stdexcept>

#include "prepost.cuh"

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

void append_point_xy(std::vector<float> &out, float x, float y, float sx,
                     float sy) {
  out.push_back(x * sx);
  out.push_back(y * sy);
}

void validate_points_rows(const std::vector<std::vector<float>> &points_xy) {
  for (const auto &p : points_xy) {
    if (p.size() != 2) {
      throw std::invalid_argument(
          "Each point row must have exactly 2 values: [x,y]");
    }
  }
}

void validate_labels_size(size_t n_points, const std::vector<int64_t> &labels) {
  if (labels.size() != n_points) {
    throw std::invalid_argument("labels size must match number of points");
  }
}

std::pair<size_t, size_t> multi_object_shape(
    const std::vector<std::vector<cv::Point2f>> &points_per_object,
    const std::vector<std::vector<int64_t>> &labels_per_object) {
  if (points_per_object.size() != labels_per_object.size()) {
    throw std::invalid_argument(
        "points_per_object and labels_per_object must have same length");
  }
  if (points_per_object.empty()) {
    throw std::invalid_argument("points_per_object must not be empty");
  }
  size_t max_m = 0;
  for (size_t i = 0; i < points_per_object.size(); ++i) {
    if (points_per_object[i].empty()) {
      throw std::invalid_argument("each object must have at least one point");
    }
    if (points_per_object[i].size() != labels_per_object[i].size()) {
      throw std::invalid_argument(
          "labels_per_object[i] size must match points_per_object[i]");
    }
    max_m = std::max(max_m, points_per_object[i].size());
  }
  const size_t n = points_per_object.size();
  if (n > SAM3_TRACKER_MAX_OBJECTS || max_m > SAM3_TRACKER_MAX_POINTS) {
    throw std::invalid_argument("N or M exceeds tracker engine limits");
  }
  return {n, max_m};
}

} // namespace

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const cv::Rect &box_roi,
                                         const cv::Size &image_size)
    : N(1) {
  const auto [sx, sy] = scale_xy(static_cast<size_t>(image_size.width),
                                 static_cast<size_t>(image_size.height));
  append_rect_xyxy(boxes_, box_roi, sx, sy);
}

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const std::vector<float> &box_xyxy,
                                         size_t image_width,
                                         size_t image_height)
    : N(1) {
  const auto [sx, sy] = scale_xy(image_width, image_height);
  append_box_xyxy(boxes_, box_xyxy, sx, sy);
}

SAM3TrackerBoxInput::SAM3TrackerBoxInput(const std::vector<cv::Rect> &box_rois,
                                         const cv::Size &image_size)
    : N(box_rois.size()) {
  if (box_rois.empty())
    return;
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
    : N(boxes_xyxy.size()) {
  if (boxes_xyxy.empty())
    return;
  const auto [sx, sy] = scale_xy(image_width, image_height);
  boxes_.reserve(boxes_xyxy.size() * 4);
  for (const auto &b : boxes_xyxy) {
    append_box_xyxy(boxes_, b, sx, sy);
  }
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(const cv::Point2f &point_xy,
                                               const cv::Size &image_size,
                                               int64_t label)
    : N(1), M(1), labels_{label} {
  const auto [sx, sy] = scale_xy(static_cast<size_t>(image_size.width),
                                 static_cast<size_t>(image_size.height));
  append_point_xy(points_, point_xy.x, point_xy.y, sx, sy);
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<float> &point_xy, size_t image_width, size_t image_height,
    int64_t label)
    : N(1), M(1), labels_{label} {
  if (point_xy.size() != 2) {
    throw std::invalid_argument(
        "Point vector must have exactly 2 values: [x,y]");
  }
  const auto [sx, sy] = scale_xy(image_width, image_height);
  append_point_xy(points_, point_xy[0], point_xy[1], sx, sy);
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<cv::Point2f> &points_xy,
    const std::vector<int64_t> &labels, const cv::Size &image_size)
    : N(points_xy.empty() ? 0 : 1), M(points_xy.size()), labels_(labels) {
  if (points_xy.empty()) {
    throw std::invalid_argument("points_xy must not be empty");
  }
  validate_labels_size(points_xy.size(), labels);
  const auto [sx, sy] = scale_xy(static_cast<size_t>(image_size.width),
                                 static_cast<size_t>(image_size.height));
  points_.reserve(M * 2);
  for (const auto &pt : points_xy) {
    append_point_xy(points_, pt.x, pt.y, sx, sy);
  }
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<std::vector<float>> &points_xy,
    const std::vector<int64_t> &labels, size_t image_width, size_t image_height)
    : N(points_xy.empty() ? 0 : 1), M(points_xy.size()), labels_(labels) {
  if (points_xy.empty()) {
    throw std::invalid_argument("points_xy must not be empty");
  }
  validate_points_rows(points_xy);
  validate_labels_size(points_xy.size(), labels);
  const auto [sx, sy] = scale_xy(image_width, image_height);
  points_.reserve(M * 2);
  for (const auto &p : points_xy) {
    append_point_xy(points_, p[0], p[1], sx, sy);
  }
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<std::vector<cv::Point2f>> &points_per_object,
    const std::vector<std::vector<int64_t>> &labels_per_object,
    const cv::Size &image_size)
    : N(multi_object_shape(points_per_object, labels_per_object).first),
      M(multi_object_shape(points_per_object, labels_per_object).second) {
  const auto [sx, sy] = scale_xy(static_cast<size_t>(image_size.width),
                                 static_cast<size_t>(image_size.height));
  points_.reserve(N * M * 2);
  labels_.reserve(N * M);
  for (size_t o = 0; o < N; ++o) {
    const auto &row = points_per_object[o];
    const auto &lab = labels_per_object[o];
    const size_t k = row.size();
    for (size_t j = 0; j < M; ++j) {
      const cv::Point2f &pt = row[j < k ? j : k - 1];
      append_point_xy(points_, pt.x, pt.y, sx, sy);
      labels_.push_back(lab[j < k ? j : k - 1]);
    }
  }
}
