#include "sam3_pcs.cuh"
#include "sam3_tracker.cuh"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

using Bytes = py::array_t<uint8_t, py::array::c_style>;
using Tokens = std::array<std::array<int64_t, SAM3Prompt::length>, 2>;
using Size = std::pair<int, int>;
using Click = std::tuple<float, float, int64_t>;

// The caller holds the NumPy owner until the synchronous CUDA operation
// returns.
static cv::Mat rgb_view(const Bytes &rgb) {
  if (rgb.ndim() != 3 || rgb.shape(2) != 3)
    throw std::invalid_argument("Expected HWC RGB uint8");
  return {static_cast<int>(rgb.shape(0)), static_cast<int>(rgb.shape(1)),
          CV_8UC3, const_cast<uint8_t *>(rgb.data())};
}

static py::array_t<uint8_t> as_array(cv::Mat mask) {
  if (mask.empty())
    return py::array_t<uint8_t>(py::array::ShapeContainer{0, 0});
  auto *owned = new cv::Mat(std::move(mask));
  py::capsule lifetime(owned,
                       [](void *ptr) { delete static_cast<cv::Mat *>(ptr); });
  return py::array_t<uint8_t>(
      {owned->rows, owned->cols},
      {static_cast<py::ssize_t>(owned->step[0]), py::ssize_t{1}}, owned->data,
      lifetime);
}

static py::list instances_many(SAM3PCS &model, const Bytes &rgb,
                               const std::vector<Tokens> &tokens,
                               std::optional<float> threshold) {
  auto image = rgb_view(rgb);
  std::vector<SAM3Prompt> prompts;
  for (const auto &token : tokens)
    prompts.push_back({token[0], token[1]});
  std::vector<std::vector<SAM3Instance>> rows;
  {
    py::gil_scoped_release release;
    rows = model.instances_many(image, prompts, threshold);
  }
  py::list results;
  for (auto &row : rows) {
    py::list instances;
    for (auto &item : row) {
      const auto &box = item.bbox;
      instances.append(
          py::make_tuple(py::make_tuple(box.x, box.y, box.width, box.height),
                         as_array(std::move(item.mask)), item.score));
    }
    results.append(instances);
  }
  return results;
}

static py::array_t<uint8_t>
points(SAM3TrackerPoints &model, const Bytes &rgb,
       const std::vector<std::vector<Click>> &clicks, Size size,
       std::optional<Bytes> prior) {
  auto image = rgb_view(rgb);
  cv::Mat mask, output;
  if (prior) {
    if (prior->ndim() != 2)
      throw std::invalid_argument("Expected a two-dimensional binary prior");
    mask = cv::Mat(prior->shape(0), prior->shape(1), CV_8UC1,
                   const_cast<uint8_t *>(prior->data()));
  }
  std::vector<std::vector<cv::Point2f>> coords(clicks.size());
  std::vector<std::vector<int64_t>> labels(clicks.size());
  for (size_t i = 0; i < clicks.size(); ++i) {
    for (const auto &[x, y, label] : clicks[i]) {
      coords[i].emplace_back(x, y);
      labels[i].push_back(label);
    }
  }
  {
    py::gil_scoped_release release;
    SAM3TrackerPointsInput input(coords, labels,
                                 cv::Size(size.first, size.second));
    output = model.interactive_segmentation(image, input, mask);
  }
  return as_array(std::move(output));
}

PYBIND11_MODULE(_sam3_trt, m) {
  py::class_<SAM3PCS>(m, "PCS")
      .def(py::init<const std::string &, float, float, const std::string &>(),
           py::call_guard<py::gil_scoped_release>())
      .def("instances_many", &instances_many)
      .def("segment",
           [](SAM3PCS &model, const Bytes &rgb, const Tokens &tokens,
              std::optional<float> threshold) {
             auto image = rgb_view(rgb);
             std::pair<cv::Mat, int> result;
             {
               py::gil_scoped_release release;
               result = model.segment(image, {tokens[0], tokens[1]}, threshold);
             }
             return py::make_tuple(as_array(std::move(result.first)),
                                   result.second);
           })
      .def("map", [](SAM3PCS &model, const Bytes &rgb, const Tokens &tokens,
                     bool semantic) {
        auto image = rgb_view(rgb);
        SAM3Prompt prompt{tokens[0], tokens[1]};
        cv::Mat mask;
        {
          py::gil_scoped_release release;
          mask = semantic ? model.semantic_segmentation(image, prompt)
                          : model.instance_segmentation(image, prompt);
        }
        return as_array(std::move(mask));
      });

  py::class_<SAM3TrackerPoints>(m, "Points")
      .def(py::init<const std::string &, float>(),
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("is_refinement", &SAM3TrackerPoints::is_refinement)
      .def("segment", &points);
  py::class_<SAM3TrackerBox>(m, "Boxes")
      .def(py::init<const std::string &, float>(),
           py::call_guard<py::gil_scoped_release>())
      .def("segment",
           [](SAM3TrackerBox &model, const Bytes &rgb,
              const std::vector<std::vector<float>> &boxes, Size size) {
             auto image = rgb_view(rgb);
             cv::Mat mask;
             {
               py::gil_scoped_release release;
               SAM3TrackerBoxInput input(boxes, size.first, size.second);
               mask = model.interactive_segmentation(image, input);
             }
             return as_array(std::move(mask));
           });
}
