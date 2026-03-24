#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "sam3_tracker.cuh"
#include "sam3_tracker_input.h"

namespace {

const std::vector<cv::Vec3b> kPalette = {
    {118, 185, 0}, {0, 159, 230},   {233, 180, 86},  {66, 228, 240},
    {178, 114, 0}, {0, 94, 213},    {167, 121, 204}, {115, 158, 0},
    {189, 76, 45}, {40, 89, 177},   {117, 62, 128},  {164, 160, 52},
    {87, 87, 87},  {60, 75, 233},   {84, 186, 60},   {13, 194, 244},
    {139, 61, 72}, {180, 105, 255}, {209, 206, 0},   {45, 82, 160},
};

void draw_help(cv::Mat &img) {
  const char *lines[] = {
      "B: draw box (Enter in ROI dialog confirms)",
      "R: reset all boxes and mask",
      "Q / Esc: quit",
  };
  int y = 22;
  for (const char *s : lines) {
    cv::putText(img, s, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                {0, 255, 255}, 1, cv::LINE_AA);
    y += 20;
  }
}

void draw_mask_overlay(cv::Mat &overlay_bgr, const cv::Mat &label_u8,
                       float alpha) {
  const int n_colors = static_cast<int>(kPalette.size());
  for (int y = 0; y < label_u8.rows; ++y) {
    const uint8_t *lb = label_u8.ptr<uint8_t>(y);
    cv::Vec3b *row = overlay_bgr.ptr<cv::Vec3b>(y);
    for (int x = 0; x < label_u8.cols; ++x) {
      const uint8_t id = lb[x];
      if (id == 0)
        continue;
      const cv::Vec3b &c = kPalette[(id - 1) % n_colors];
      cv::Vec3b &p = row[x];
      p[0] = cv::saturate_cast<uchar>(alpha * c[0] + (1.f - alpha) * p[0]);
      p[1] = cv::saturate_cast<uchar>(alpha * c[1] + (1.f - alpha) * p[1]);
      p[2] = cv::saturate_cast<uchar>(alpha * c[2] + (1.f - alpha) * p[2]);
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  const std::string image_path =
      (argc >= 2) ? std::string(argv[1]) : DEFAULT_IMAGE_PATH;
  const std::string engine_path =
      (argc >= 3) ? std::string(argv[2]) : SAM3_TRACKER_DEFAULT_PLAN_PATH;

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load: " << image_path << std::endl;
    return 1;
  }

  const cv::Size image_size(image.cols, image.rows);
  const std::string win = "Interactive box segmentation";
  std::vector<cv::Rect> boxes;
  cv::Mat display = image.clone();
  cv::Mat last_labels;

  std::cout
      << "Draw multiple boxes; each ROI confirm (Enter) runs inference on all "
         "boxes so far.\n";

  SAM3Tracker tracker(engine_path);

  for (;;) {
    display = image.clone();
    if (!last_labels.empty())
      draw_mask_overlay(display, last_labels, 0.45f);
    for (const auto &r : boxes)
      cv::rectangle(display, r, {0, 255, 0}, 2, cv::LINE_AA);
    draw_help(display);
    cv::imshow(win, display);

    const int k = cv::waitKey(30) & 0xff;
    if (k == 'q' || k == 27)
      break;
    if (k == 'r') {
      boxes.clear();
      last_labels = cv::Mat();
      continue;
    }
    if (k != 'b' && k != 'B')
      continue;

    const cv::Rect roi = cv::selectROI(win, display, false, false);
    if (roi.width <= 0 || roi.height <= 0)
      continue;

    boxes.push_back(roi);
    try {
      SAM3TrackerBoxInput box_input(boxes, image_size);
      SAM3TrackerInteractiveBoxesOnly spec(box_input);
      last_labels = tracker.interactive_segmentation(image, spec);
    } catch (const std::exception &e) {
      std::cerr << e.what() << std::endl;
      boxes.pop_back();
      last_labels = cv::Mat();
    }
  }

  cv::destroyAllWindows();
  return 0;
}
