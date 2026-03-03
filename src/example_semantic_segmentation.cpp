#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "segment_anything_3/sam3.cuh"

namespace {

// Color map for semantic segmentation (this executable only). BGR for OpenCV.
// Single foreground color or small palette for semantic overlay.
static const std::vector<cv::Vec3b> kSemanticColorMap = {
    {118, 185, 0},  // teal (main foreground)
    {0, 159, 230},  // orange
    {233, 180, 86}, // sky blue
    {66, 228, 240}, // yellow
};

void print_usage(const char *prog) {
  std::cerr << "Usage: " << prog << " <image_path> [sam3_trt_path]\n"
            << "  image_path     Path to input image (required).\n"
            << "  sam3_trt_path  Path to SAM3 TensorRT plan file (optional).\n"
            << "                 Default: onnx_tensorrt/sam3_fp16.plan\n";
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
  cv::Mat semantic_vis = sam3.semantic_segmentation(image);

  // Overlay mask with image
  const float overlay_alpha = 0.45f;
  const cv::Vec3b overlay_color =
      kSemanticColorMap.empty() ? cv::Vec3b(0, 255, 0) : kSemanticColorMap[0];
  cv::Mat overlay = image.clone();
  for (int y = 0; y < semantic_vis.rows; ++y) {
    const uint8_t *semantic = semantic_vis.ptr<uint8_t>(y);
    cv::Vec3b *row = overlay.ptr<cv::Vec3b>(y);
    for (int x = 0; x < semantic_vis.cols; ++x) {
      if (semantic[x] == 255) {
        cv::Vec3b &p = row[x];
        p[0] = cv::saturate_cast<uchar>(overlay_alpha * overlay_color[0] +
                                        (1.f - overlay_alpha) * p[0]);
        p[1] = cv::saturate_cast<uchar>(overlay_alpha * overlay_color[1] +
                                        (1.f - overlay_alpha) * p[1]);
        p[2] = cv::saturate_cast<uchar>(overlay_alpha * overlay_color[2] +
                                        (1.f - overlay_alpha) * p[2]);
      }
    }
  }

  cv::imshow("Semantic overlay", overlay);
  cv::waitKey(0);
  return 0;
}
