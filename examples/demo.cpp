#include "demo_ui.h"
#include "sam3_tracker.cuh"
#include <opencv2/imgcodecs.hpp>
#ifdef SAM3_WITH_TOKENIZER
#include "sam3_pcs.cuh"
#include "sam3_tokenizer.h"
#endif

#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <variant>

namespace {
using namespace demo;

template <class Predict>
SAM3Mask run(const char *name, bool benchmark, Predict predict) {
  auto result = predict();
  if (!benchmark)
    return result;

  // Warm up above. Time inference with the same prepared prompt on every call.
  using Clock = std::chrono::steady_clock;
  std::vector<double> times(100);
  for (double &ms : times) {
    auto start = Clock::now();
    predict();
    ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  cv::Scalar mean, deviation;
  cv::meanStdDev(times, mean, deviation);
  const double sample_std = deviation[0] * std::sqrt(double(times.size()) / (times.size() - 1));
  auto [low, high] = std::minmax_element(times.begin(), times.end());
  std::cout << name << " (" << times.size() << " runs, ms)  mean " << mean[0]
            << "  std " << sample_std << "  min " << *low << "  max " << *high << '\n';
  return result;
}

class Models {
public:
  explicit Models(const cv::CommandLineParser &args)
      : pcs_(args.get<std::string>("plan")), boxes_(args.get<std::string>("box-plan")),
        points_(args.get<std::string>("points-plan")),
        tokenizer_path_(args.get<std::string>("tokenizer")) {}

  Mode initial_mode() const {
#ifdef SAM3_WITH_TOKENIZER
    if (std::filesystem::is_regular_file(pcs_))
      return Mode::Instances;
#endif
    if (std::filesystem::is_regular_file(boxes_))
      return Mode::Boxes;
    if (std::filesystem::is_regular_file(points_))
      return Mode::Points;
#ifdef SAM3_WITH_TOKENIZER
    return Mode::Instances;
#else
    return Mode::Boxes;
#endif
  }

  SAM3Mask predict(const Prompts &input, const SAM3RGBView &rgb,
                   SAM3Size preview, bool benchmark = false) {
    if (input.mode == Mode::Boxes) {
      auto &model = load<SAM3TrackerBox>(boxes_, "box");
      if (input.boxes.empty())
        return {};
      SAM3TrackerBoxInput boxes(input.boxes, preview);
      return run("Boxes", benchmark, [&] { return model.interactive_segmentation(rgb, boxes); });
    }
    if (input.mode == Mode::Points) {
      auto &model = load<SAM3TrackerPoints>(points_, "points");
      if (input.points.empty())
        return {};
      SAM3TrackerPointsInput points(input.points, input.labels, preview);
      return run("Points", benchmark, [&] { return model.interactive_segmentation(rgb, points); });
    }
#ifdef SAM3_WITH_TOKENIZER
    auto &model = load<SAM3PCS>(pcs_, "pcs");
    if (!tokenizer_)
      tokenizer_.emplace(tokenizer_path_);
    const auto prompt = tokenizer_->encode(input.text);
    if (input.mode == Mode::Semantic)
      return run("Semantic", benchmark, [&] { return model.semantic_segmentation(rgb, prompt); });
    return run("Instances", benchmark, [&] { return model.instance_segmentation(rgb, prompt); });
#else
    throw std::runtime_error("Text modes require SAM3_WITH_TOKENIZER=ON");
#endif
  }

private:
  // Only one plan occupies GPU memory. Both text modes use the same PCS context.
  template <class Model>
  Model &load(const std::string &path, const std::string &name) {
    if (auto *current = std::get_if<Model>(&engine_))
      return *current;
    if (!std::filesystem::is_regular_file(path)) {
      std::cerr << "Cannot find " << path << '\n';
      throw std::runtime_error("Missing plan. Run python sam3_trt/build.py " +
                               name);
    }
    return engine_.emplace<Model>(path);
  }

  std::string pcs_, boxes_, points_, tokenizer_path_;
#ifdef SAM3_WITH_TOKENIZER
  std::optional<SAM3Tokenizer> tokenizer_;
  std::variant<std::monostate, SAM3PCS, SAM3TrackerBox, SAM3TrackerPoints> engine_;
#else
  std::variant<std::monostate, SAM3TrackerBox, SAM3TrackerPoints> engine_;
#endif
};

void benchmark(Models &models, const SAM3RGBView &rgb,
               const std::string &text) {
  Prompts input{Mode::Instances, text};
#ifdef SAM3_WITH_TOKENIZER
  models.predict(input, rgb, rgb.size(), true);
  input.mode = Mode::Semantic;
  models.predict(input, rgb, rgb.size(), true);
#endif
  input.mode = Mode::Boxes;
  input.boxes.push_back(
      {rgb.width / 4, rgb.height / 4, rgb.width / 2, rgb.height / 2});
  models.predict(input, rgb, rgb.size(), true);
  input.mode = Mode::Points;
  input.points = {{{rgb.width * 0.5f, rgb.height * 0.5f}}};
  input.labels = {{1}};
  models.predict(input, rgb, rgb.size(), true);
}

} // namespace

int main(int argc, char **argv) try {
  const cv::CommandLineParser args(argc, argv,
      "{help h ?     | | Show usage }"
      "{@prompt      |cat| Initial text prompt }"
      "{image        |" DEFAULT_IMAGE_PATH "| Input image }"
      "{plan         |" SAM3_DEFAULT_PLAN_PATH "| PCS plan }"
      "{tokenizer    |" SAM3_DEFAULT_TOKENIZER_PATH "| Tokenizer JSON }"
      "{box-plan     |" SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH "| Box plan }"
      "{points-plan  |" SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH "| Points plan }"
      "{benchmark    | | Time all modes without opening a window }");
  if (args.has("help")) {
    args.printMessage();
    return 0;
  }
  const auto path = args.get<std::string>("image");
  const auto text = args.get<std::string>(0);
  Models models(args);
  const cv::Mat image = cv::imread(path);
  if (image.empty())
    throw std::runtime_error("Cannot read " + path);
  cv::Mat pixels;
  cv::cvtColor(image, pixels, cv::COLOR_BGR2RGB);
  const SAM3RGBView rgb{pixels.data, pixels.cols, pixels.rows, pixels.step[0]};
  if (args.has("benchmark")) {
    benchmark(models, rgb, text);
    return 0;
  }

  const double scale = std::min({1.0, 1200.0 / image.cols, 800.0 / image.rows});
  cv::Mat preview;
  cv::resize(image, preview, {}, scale, scale, cv::INTER_AREA);
  demo::Viewer viewer(
      preview,
      [&](const demo::Prompts &input) {
        return models.predict(input, rgb, {preview.cols, preview.rows});
      },
      models.initial_mode(), text);
  viewer.run();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
