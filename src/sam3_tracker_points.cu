#include "sam3_tracker_points.cuh"
#include "mask_prior.h"

#include <algorithm>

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

std::pair<size_t, size_t>
multi_object_shape(const std::vector<std::vector<SAM3Point>> &points_per_object,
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
  if (n > SAM3_TRACKER_MAX_OBJECTS || max_m > (n == 1 ? SAM3_REFINE_MAX_POINTS : SAM3_TRACKER_MAX_POINTS)) {
    throw std::invalid_argument("N or M exceeds tracker engine limits");
  }
  return {n, max_m};
}

} // namespace

SAM3TrackerPointsInput::SAM3TrackerPointsInput(size_t n_points_objects,
                                               size_t points_per_object,
                                               std::vector<float> points,
                                               std::vector<int64_t> labels)
    : points_n_(n_points_objects), points_m_(points_per_object),
      points_(std::move(points)), labels_(std::move(labels)) {
  if (points_n_ == 0 || points_m_ == 0) {
    throw std::invalid_argument("points input must contain at least one point");
  }
  if (points_n_ > SAM3_TRACKER_MAX_OBJECTS ||
      points_m_ > (points_n_ == 1 ? SAM3_REFINE_MAX_POINTS : SAM3_TRACKER_MAX_POINTS)) {
    throw std::invalid_argument("N or M exceeds tracker engine limits");
  }
  if (std::any_of(labels_.begin(), labels_.end(),
                  [](int64_t label) { return label != 0 && label != 1; }))
    throw std::invalid_argument("Point labels must be 0 or 1");
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(const SAM3Point &point_xy,
                                               const SAM3Size &image_size,
                                               int64_t label)
    : SAM3TrackerPointsInput(
          1, 1,
          [&]() {
            std::vector<float> points;
            const auto [sx, sy] =
                scale_xy(static_cast<size_t>(image_size.width),
                         static_cast<size_t>(image_size.height));
            points.reserve(2);
            append_point_xy(points, point_xy.x, point_xy.y, sx, sy);
            return points;
          }(),
          {label}) {
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<float> &point_xy, size_t image_width, size_t image_height,
    int64_t label)
    : SAM3TrackerPointsInput(
          1, 1,
          [&]() {
            if (point_xy.size() != 2) {
              throw std::invalid_argument(
                  "Point vector must have exactly 2 values: [x,y]");
            }
            std::vector<float> points;
            const auto [sx, sy] = scale_xy(image_width, image_height);
            points.reserve(2);
            append_point_xy(points, point_xy[0], point_xy[1], sx, sy);
            return points;
          }(),
          {label}) {}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<SAM3Point> &points_xy, const std::vector<int64_t> &labels,
    const SAM3Size &image_size)
    : SAM3TrackerPointsInput(
          1, points_xy.size(),
          [&]() {
            if (points_xy.empty()) {
              throw std::invalid_argument("points_xy must not be empty");
            }
            std::vector<float> points;
            const auto [sx, sy] =
                scale_xy(static_cast<size_t>(image_size.width),
                         static_cast<size_t>(image_size.height));
            points.reserve(points_xy.size() * 2);
            for (const auto &pt : points_xy) {
              append_point_xy(points, pt.x, pt.y, sx, sy);
            }
            return points;
          }(),
          labels) {
  validate_labels_size(points_m_, labels_);
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<std::vector<float>> &points_xy,
    const std::vector<int64_t> &labels, size_t image_width, size_t image_height)
    : SAM3TrackerPointsInput(
          1, points_xy.size(),
          [&]() {
            if (points_xy.empty()) {
              throw std::invalid_argument("points_xy must not be empty");
            }
            validate_points_rows(points_xy);
            std::vector<float> points;
            const auto [sx, sy] = scale_xy(image_width, image_height);
            points.reserve(points_xy.size() * 2);
            for (const auto &p : points_xy) {
              append_point_xy(points, p[0], p[1], sx, sy);
            }
            return points;
          }(),
          labels) {
  validate_labels_size(points_m_, labels_);
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(
    const std::vector<std::vector<SAM3Point>> &points_per_object,
    const std::vector<std::vector<int64_t>> &labels_per_object,
    const SAM3Size &image_size)
    : SAM3TrackerPointsInput(
          multi_object_shape(points_per_object, labels_per_object).first,
          multi_object_shape(points_per_object, labels_per_object).second,
          [&]() {
            std::vector<float> points;
            const auto [n, p] =
                multi_object_shape(points_per_object, labels_per_object);
            const auto [sx, sy] =
                scale_xy(static_cast<size_t>(image_size.width),
                         static_cast<size_t>(image_size.height));
            points.reserve(n * p * 2);
            for (size_t o = 0; o < n; ++o) {
              const auto &row = points_per_object[o];
              const size_t k = row.size();
              for (size_t j = 0; j < p; ++j) {
                const SAM3Point &pt = row[j < k ? j : k - 1];
                append_point_xy(points, pt.x, pt.y, sx, sy);
              }
            }
            return points;
          }(),
          [&]() {
            const auto [n, p] =
                multi_object_shape(points_per_object, labels_per_object);
            std::vector<int64_t> labels;
            labels.reserve(n * p);
            for (size_t o = 0; o < n; ++o) {
              const auto &lab = labels_per_object[o];
              const size_t k = lab.size();
              for (size_t j = 0; j < p; ++j) {
                labels.push_back(lab[j < k ? j : k - 1]);
              }
            }
            return labels;
          }()) {
}

SAM3TrackerPoints::SAM3TrackerPoints(const std::string &engine_path,
                                     float mask_threshold)
    : SAM3TrackerBase(engine_path, mask_threshold, Plan::Points) {}

bool SAM3TrackerPoints::is_refinement() const {
  return trt_input_buffers_map_.count("prior") != 0;
}

void SAM3TrackerPoints::set_tracker_input_(
    const SAM3TrackerPointsInput &points_input) {
  for (const char *name : {"input_points", "input_labels"}) {
    auto dims = trt_input_dims_map_.at(name);
    dims.d[1] = static_cast<int>(points_input.n());
    dims.d[2] = static_cast<int>(points_input.m());
    if (!trt_ctx_->setInputShape(name, dims))
      throw std::runtime_error(std::string("Failed to set input shape for ") + name);
  }
  upload_input_("input_points", points_input.points_data(), points_input.points_bytes());
  upload_input_("input_labels", points_input.labels_data(), points_input.labels_bytes());
}

SAM3Mask SAM3TrackerPoints::interactive_segmentation(
    const SAM3RGBView &input_image, const SAM3TrackerPointsInput &points_input,
    const SAM3MaskView &prior) {
  const bool refine = is_refinement();
  if (!refine && (!prior.empty() || points_input.m() > SAM3_TRACKER_MAX_POINTS))
    throw std::invalid_argument("Mask priors and more than 32 clicks require a refinement plan");
  if (refine && points_input.n() != 1)
    throw std::invalid_argument("A refinement plan accepts one object");

  // Keep both sources alive through the stream synchronization in inference().
  std::vector<float> logits;
  const bool has_prior = !prior.empty();
  set_tracker_input_(points_input);
  if (refine) {
    logits = sam3_mask_logits(prior, {SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT});
    upload_input_("prior", logits.data(), logits.size() * sizeof(float));
    upload_input_("has_prior", &has_prior, sizeof(has_prior));
  }
  preprocess_input_image_(input_image);
  return inference(input_image, points_input.n());
}
