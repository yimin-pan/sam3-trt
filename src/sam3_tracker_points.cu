#include "sam3_tracker_points.cuh"

#include <algorithm>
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
}

SAM3TrackerPointsInput::SAM3TrackerPointsInput(const cv::Point2f &point_xy,
                                               const cv::Size &image_size,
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
          {label}) {}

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
    const std::vector<cv::Point2f> &points_xy,
    const std::vector<int64_t> &labels, const cv::Size &image_size)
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
    const std::vector<std::vector<cv::Point2f>> &points_per_object,
    const std::vector<std::vector<int64_t>> &labels_per_object,
    const cv::Size &image_size)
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
                const cv::Point2f &pt = row[j < k ? j : k - 1];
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
          }()) {}

SAM3TrackerPoints::SAM3TrackerPoints(const std::string &engine_path,
                                     float mask_threshold)
    : SAM3TrackerBase(engine_path, mask_threshold) {}

void SAM3TrackerPoints::set_tracker_input_(
    const SAM3TrackerPointsInput &points_input) {
  auto points_dims_it = trt_input_dims_map_.find("input_points");
  auto points_buf_it = trt_input_buffers_map_.find("input_points");
  auto labels_dims_it = trt_input_dims_map_.find("input_labels");
  auto labels_buf_it = trt_input_buffers_map_.find("input_labels");
  if (points_dims_it == trt_input_dims_map_.end() ||
      points_buf_it == trt_input_buffers_map_.end() || points_buf_it->second == nullptr ||
      labels_dims_it == trt_input_dims_map_.end() ||
      labels_buf_it == trt_input_buffers_map_.end() || labels_buf_it->second == nullptr) {
    std::ostringstream oss;
    oss << "Engine missing required points inputs. Available inputs: ";
    bool first = true;
    for (const auto &kv : trt_input_buffers_map_) {
      if (!first)
        oss << ", ";
      oss << kv.first;
      first = false;
    }
    throw std::runtime_error(oss.str());
  }

  nvinfer1::Dims input_points_dims = points_dims_it->second;
  for (int i = 0; i < input_points_dims.nbDims; ++i) {
    if (input_points_dims.d[i] < 0) {
      input_points_dims.d[i] = 1;
    }
  }
  if (input_points_dims.nbDims < 3) {
    throw std::runtime_error("input_points rank must be at least 3");
  }
  input_points_dims.d[input_points_dims.nbDims - 3] =
      static_cast<int>(points_input.n());
  input_points_dims.d[input_points_dims.nbDims - 2] =
      static_cast<int>(points_input.m());
  if (!trt_ctx_->setInputShape("input_points", input_points_dims)) {
    throw std::runtime_error("Failed to set input shape for input_points");
  }
  points_dims_it->second = input_points_dims;

  nvinfer1::Dims input_labels_dims = labels_dims_it->second;
  for (int i = 0; i < input_labels_dims.nbDims; ++i) {
    if (input_labels_dims.d[i] < 0) {
      input_labels_dims.d[i] = 1;
    }
  }
  if (input_labels_dims.nbDims < 2) {
    throw std::runtime_error("input_labels rank must be at least 2");
  }
  input_labels_dims.d[input_labels_dims.nbDims - 2] =
      static_cast<int>(points_input.n());
  input_labels_dims.d[input_labels_dims.nbDims - 1] =
      static_cast<int>(points_input.m());
  if (!trt_ctx_->setInputShape("input_labels", input_labels_dims)) {
    throw std::runtime_error("Failed to set input shape for input_labels");
  }
  labels_dims_it->second = input_labels_dims;

  if (is_zerocopy_) {
    std::memcpy(trt_host_buffers_map_["input_points"],
                points_input.points_data(), points_input.points_bytes());
    std::memcpy(trt_host_buffers_map_["input_labels"],
                points_input.labels_data(), points_input.labels_bytes());
  } else {
    cuda_check(cudaMemcpyAsync(points_buf_it->second, points_input.points_data(),
                               points_input.points_bytes(),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_points to device");
    cuda_check(cudaMemcpyAsync(labels_buf_it->second, points_input.labels_data(),
                               points_input.labels_bytes(),
                               cudaMemcpyHostToDevice, sam3_stream_),
               "async memcpy input_labels to device");
  }
}

cv::Mat SAM3TrackerPoints::interactive_segmentation(
    const cv::Mat &input_image, const SAM3TrackerPointsInput &points_input,
    const cv::Mat &prior) {
  const bool refine = trt_input_buffers_map_.count("prior");
  if (!refine && (!prior.empty() || points_input.m() > SAM3_TRACKER_MAX_POINTS))
    throw std::invalid_argument("Mask priors and more than 32 clicks require a refinement plan");
  if (refine && points_input.n() != 1)
    throw std::invalid_argument("A refinement plan accepts one object");

  set_tracker_input_(points_input);
  if (refine) {
    const auto dims = trt_input_dims_map_.at("prior");
    cv::Mat logits = cv::Mat::zeros(dims.d[2], dims.d[3], CV_32F);
    const bool has_prior = !prior.empty();
    if (has_prior) {
      cv::Mat binary;
      cv::compare(prior, 0, binary, cv::CMP_NE);
      cv::Mat resized;
      cv::resize(binary, resized, logits.size(), 0, 0, cv::INTER_AREA);
      resized.convertTo(logits, CV_32F, 16.0 / 255.0, -8.0);
    }
    auto upload = [this](const char *name, const void *src, size_t bytes) {
      if (is_zerocopy_)
        std::memcpy(trt_host_buffers_map_.at(name), src, bytes);
      else
        cuda_check(cudaMemcpyAsync(trt_input_buffers_map_.at(name), src, bytes,
                                   cudaMemcpyHostToDevice, sam3_stream_), name);
    };
    upload("prior", logits.data, logits.total() * sizeof(float));
    upload("has_prior", &has_prior, sizeof(has_prior));
  }
  preprocess_input_image_(input_image);
  return inference(input_image, points_input.n());
}
