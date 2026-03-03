#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "segment_anything_3/sam3.cuh"

namespace {

const int kNumRuns = 100;

void print_usage(const char *prog) {
  std::cerr << "Usage: " << prog << " <image_path> [sam3_trt_path]\n"
            << "  image_path     Path to input image (required).\n"
            << "  sam3_trt_path  Path to SAM3 TensorRT plan file (optional).\n"
            << "                 Default: onnx_tensorrt/sam3_fp16.plan\n";
}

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
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  const std::string image_path(argv[1]);
  std::string sam3_trt_path = "onnx_tensorrt/sam3_fp16.plan";
  if (argc >= 3)
    sam3_trt_path = std::string(argv[2]);

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load image: " << image_path << std::endl;
    return 1;
  }

  std::cout << "Loading engine: " << sam3_trt_path << std::endl;
  SAM3 sam3(sam3_trt_path);
  std::cout << "Image: " << image.cols << "x" << image.rows << std::endl;

  // Warmup
  (void)sam3.instance_segmentation(image);
  (void)sam3.semantic_segmentation(image);

  std::vector<double> instance_times_ms;
  instance_times_ms.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    (void)sam3.instance_segmentation(image);
    auto t1 = std::chrono::high_resolution_clock::now();
    instance_times_ms.push_back(
        1e-6 * static_cast<double>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                       .count()));
  }

  std::vector<double> semantic_times_ms;
  semantic_times_ms.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    (void)sam3.semantic_segmentation(image);
    auto t1 = std::chrono::high_resolution_clock::now();
    semantic_times_ms.push_back(
        1e-6 * static_cast<double>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                       .count()));
  }

  Stats instance_stats = compute_stats(instance_times_ms);
  Stats semantic_stats = compute_stats(semantic_times_ms);

  std::cout << "\n--- Instance segmentation ---\n";
  print_stats("Instance segmentation", instance_stats);

  std::cout << "\n--- Semantic segmentation ---\n";
  print_stats("Semantic segmentation", semantic_stats);

  return 0;
}
