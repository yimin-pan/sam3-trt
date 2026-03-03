#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "segment_anything_3/sam3.cuh"

namespace {

// BGR color palette for instance overlay (this executable only)
static const std::vector<cv::Vec3b> kInstanceColorPalette = {
    {118, 185, 0},   {0, 159, 230},   {233, 180, 86},   {66, 228, 240},
    {178, 114, 0},   {0, 94, 213},    {167, 121, 204},  {115, 158, 0},
    {189, 76, 45},   {40, 89, 177},   {117, 62, 128},   {164, 160, 52},
    {87, 87, 87},    {60, 75, 233},   {84, 186, 60},    {13, 194, 244},
    {139, 61, 72},   {180, 105, 255}, {209, 206, 0},    {45, 82, 160},
};

void print_usage(const char *prog) {
  std::cerr << "Usage: " << prog << " <image_path> [sam3_trt_path]\n"
            << "  image_path     Path to input image (required).\n"
            << "  sam3_trt_path  Path to SAM3 TensorRT plan file (optional).\n"
            << "                 Default: onnx_tensorrt/sam3_fp16.plan\n";
}

} // namespace

int main(int argc, char **argv) {

  // Check if number of arguments
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  // TensorRT plan path
  const std::string image_path(argv[1]);
  std::string sam3_trt_path = "onnx_tensorrt/sam3_fp16.plan";
  if (argc >= 3) {
    sam3_trt_path = std::string(argv[2]);
  }

  // Load image
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load image: " << image_path << std::endl;
    return 1;
  }

  // Run inference
  std::cout << "Loading engine: " << sam3_trt_path << std::endl;
  SAM3 sam3(sam3_trt_path);
  cv::Mat label_map = sam3.instance_segmentation(image);
  if (label_map.empty()) {
    std::cerr << "instance_segmentation returned empty." << std::endl;
    return 1;
  }
  std::set<uint8_t> unique_values(label_map.begin<uint8_t>(),
                                  label_map.end<uint8_t>());
  std::cout << "Number of instances: " << unique_values.size() << std::endl;

  // Overlay: each pixel's label (gray value) maps to a color from local palette
  const float overlay_alpha = 0.45f;
  cv::Mat overlay = image.clone();
  const int n_colors = static_cast<int>(kInstanceColorPalette.size());
  for (int y = 0; y < label_map.rows; ++y) {
    const uint8_t *labels = label_map.ptr<uint8_t>(y);
    cv::Vec3b *row = overlay.ptr<cv::Vec3b>(y);
    for (int x = 0; x < label_map.cols; ++x) {
      const uint8_t label = labels[x];
      if (label > 0) {
        const cv::Vec3b &c = kInstanceColorPalette[(label - 1) % n_colors];
        cv::Vec3b &p = row[x];
        p[0] = cv::saturate_cast<uchar>(overlay_alpha * c[0] + (1.f - overlay_alpha) * p[0]);
        p[1] = cv::saturate_cast<uchar>(overlay_alpha * c[1] + (1.f - overlay_alpha) * p[1]);
        p[2] = cv::saturate_cast<uchar>(overlay_alpha * c[2] + (1.f - overlay_alpha) * p[2]);
      }
    }
  }

  cv::imshow("Instance segmentation", overlay);
  cv::waitKey(0);
}
