#include "demo_ui.h"

#include <stdexcept>

int main() {
  using namespace demo;
  cv::Mat image = cv::Mat::zeros(60, 80, CV_8UC3);
  Prompts last{};
  bool missing_points = false;
  auto predict = [&](const Prompts &input) -> SAM3Mask {
    if (input.mode == Mode::Points && missing_points)
      throw std::runtime_error("Missing points plan");
    if (input.text == "bad")
      throw std::invalid_argument("Rejected test prompt");
    last = input;
    if ((input.mode == Mode::Boxes && input.boxes.empty()) ||
        (input.mode == Mode::Points && input.points.empty()))
      return {};
    SAM3Mask mask({10, 10});
    std::fill(mask.pixels.begin(), mask.pixels.end(), 1);
    return mask;
  };
  Viewer viewer(image, predict, Mode::Instances, "cat");
  const auto pixel = [&] { return viewer.render().at<cv::Vec3b>(0, 0); };
  CV_Assert(last.mode == Mode::Instances && pixel() != cv::Vec3b{});

  // Shortcut keys are literal text while editing.
  for (char key : std::string("tred q4x\b\n"))
    CV_Assert(viewer.key(key));
  CV_Assert(last.text == "red q4" && last.mode == Mode::Instances);
  for (char key : std::string("tbad\ntdog\x1b"))
    CV_Assert(viewer.key(key));
  viewer.key('2');
  CV_Assert(last.mode == Mode::Semantic && last.text == "red q4");
  CV_Assert(pixel()[1] > 0 && pixel()[0] == 0);
  viewer.key('r');
  CV_Assert(pixel() == cv::Vec3b{});

  viewer.key('3');
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 50, 40, 0);
  viewer.mouse(cv::EVENT_LBUTTONUP, 10, 15, 0);
  CV_Assert(last.mode == Mode::Boxes && last.boxes.empty());
  viewer.key(13);
  CV_Assert(last.boxes.size() == 1);
  auto box = last.boxes[0];
  CV_Assert(cv::Rect(box.x, box.y, box.width, box.height) ==
            cv::Rect(10, 15, 40, 25));

  missing_points = true;
  viewer.key('4');
  CV_Assert(pixel() != cv::Vec3b{});
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 15, 20, 0);
  viewer.mouse(cv::EVENT_LBUTTONUP, 30, 40, 0);
  viewer.key(13);
  CV_Assert(last.boxes.size() == 2);
  missing_points = false;
  viewer.key('4');
  CV_Assert(last.mode == Mode::Points && last.boxes.empty() && pixel() == cv::Vec3b{});
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 50, 70, 0); // Below the image.
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 20, 25, 0);
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 25, 25, cv::EVENT_FLAG_SHIFTKEY);
  viewer.key(13);
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 40, 35, 0);
  CV_Assert(last.labels == std::vector<std::vector<int64_t>>({{1, 0}, {1}}));
  viewer.key('r');
  viewer.mouse(cv::EVENT_LBUTTONDOWN, 10, 10, 0);
  CV_Assert(last.points.size() == 1 && last.points[0].size() == 1);
  viewer.key('1');
  CV_Assert(last.mode == Mode::Instances && last.points.empty() && last.text == "red q4");
  CV_Assert(!viewer.key('q'));
}
