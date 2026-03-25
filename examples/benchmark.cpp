#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "sam3_pcs.cuh"
#include "sam3_tracker.cuh"
#include "utils.h"

namespace {

const int kNumRuns = 100;

struct Stats {
  double mean_ms = 0;
  double std_ms = 0;
  double min_ms = 0;
  double max_ms = 0;
};

Stats compute_stats(const std::vector<double> &times_ms) {
  Stats s;
  if (times_ms.empty())
    return s;
  double sum = 0;
  for (double t : times_ms)
    sum += t;
  s.mean_ms = sum / static_cast<double>(times_ms.size());
  double var = 0;
  for (double t : times_ms)
    var += (t - s.mean_ms) * (t - s.mean_ms);
  s.std_ms = times_ms.size() > 1
                 ? std::sqrt(var / static_cast<double>(times_ms.size() - 1))
                 : 0;
  s.min_ms = times_ms[0];
  s.max_ms = times_ms[0];
  for (double t : times_ms) {
    if (t < s.min_ms)
      s.min_ms = t;
    if (t > s.max_ms)
      s.max_ms = t;
  }
  return s;
}

void print_stats(const char *label, const Stats &s) {
  std::cout << label << " (" << kNumRuns << " runs)\n"
            << "  mean: " << s.mean_ms << " ms\n"
            << "  std:  " << s.std_ms << " ms\n"
            << "  min:  " << s.min_ms << " ms\n"
            << "  max:  " << s.max_ms << " ms\n";
}

} // namespace

int main(int argc, char **argv) {
  const std::string image_path =
      (argc >= 2) ? std::string(argv[1]) : DEFAULT_IMAGE_PATH;
  std::string sam3_trt_path =
      (argc >= 3) ? std::string(argv[2]) : SAM3_DEFAULT_PLAN_PATH;
  std::string sam3_prompt_path =
      (argc >= 4) ? std::string(argv[3]) : SAM3_DEFAULT_PROMPT_PATH;
  std::string tracker_box_trt_path =
      (argc >= 5) ? std::string(argv[4]) : SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH;
  std::string tracker_points_trt_path = (argc >= 6)
                                            ? std::string(argv[5])
                                            : SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH;

  // load image
  std::cout << "Loading image: " << image_path << std::endl;
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load image: " << image_path << std::endl;
    segment_anything_3::print_usage(argv[0]);
    return 1;
  }
  std::cout << "Image: " << image.cols << "x" << image.rows << std::endl;

  // load engine
  std::cout << "Loading engine: " << sam3_trt_path << std::endl;
  SAM3PCS sam3(sam3_trt_path);

  // load prompt
  std::cout << "Loading prompt: " << sam3_prompt_path << std::endl;
  SAM3Prompt prompt(sam3_prompt_path);

  // Benchmark instance segmentation
  std::cout << "Benchmarking instance segmentation..." << std::endl;
  (void)sam3.instance_segmentation(image, prompt);
  std::vector<double> instance_times_ms;
  instance_times_ms.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    (void)sam3.instance_segmentation(image, prompt);
    auto t1 = std::chrono::high_resolution_clock::now();
    instance_times_ms.push_back(
        1e-6 * static_cast<double>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                       .count()));
  }
  Stats instance_stats = compute_stats(instance_times_ms);
  print_stats("Instance segmentation", instance_stats);

  // Benchmark semantic segmentation
  std::cout << "Benchmarking semantic segmentation..." << std::endl;
  (void)sam3.semantic_segmentation(image, prompt);
  std::vector<double> semantic_times_ms;
  semantic_times_ms.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    (void)sam3.semantic_segmentation(image, prompt);
    auto t1 = std::chrono::high_resolution_clock::now();
    semantic_times_ms.push_back(
        1e-6 * static_cast<double>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                       .count()));
  }
  Stats semantic_stats = compute_stats(semantic_times_ms);
  print_stats("Semantic segmentation", semantic_stats);

  // Benchmark interactive box segmentation (single center box).
  std::cout << "Loading tracker box engine: " << tracker_box_trt_path
            << std::endl;
  SAM3TrackerBox tracker_box(tracker_box_trt_path);
  const int box_w = image.cols / 2;
  const int box_h = image.rows / 2;
  const cv::Rect center_box((image.cols - box_w) / 2, (image.rows - box_h) / 2,
                            box_w, box_h);
  const SAM3TrackerBoxInput box_input(center_box, image.size());

  std::cout << "Benchmarking interactive box segmentation..." << std::endl;
  (void)tracker_box.interactive_segmentation(image, box_input);
  std::vector<double> box_times_ms;
  box_times_ms.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    (void)tracker_box.interactive_segmentation(image, box_input);
    auto t1 = std::chrono::high_resolution_clock::now();
    box_times_ms.push_back(
        1e-6 * static_cast<double>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                       .count()));
  }
  Stats box_stats = compute_stats(box_times_ms);
  print_stats("Interactive box segmentation", box_stats);

  // Benchmark interactive points segmentation (single center positive point).
  std::cout << "Loading tracker points engine: " << tracker_points_trt_path
            << std::endl;
  SAM3TrackerPoints tracker_points(tracker_points_trt_path);
  const cv::Point2f center_point(static_cast<float>(image.cols) * 0.5f,
                                 static_cast<float>(image.rows) * 0.5f);
  const SAM3TrackerPointsInput points_input(center_point, image.size(), 1);

  std::cout << "Benchmarking interactive points segmentation..." << std::endl;
  (void)tracker_points.interactive_segmentation(image, points_input);
  std::vector<double> points_times_ms;
  points_times_ms.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    (void)tracker_points.interactive_segmentation(image, points_input);
    auto t1 = std::chrono::high_resolution_clock::now();
    points_times_ms.push_back(
        1e-6 * static_cast<double>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                       .count()));
  }
  Stats points_stats = compute_stats(points_times_ms);
  print_stats("Interactive points segmentation", points_stats);

  return 0;
}
