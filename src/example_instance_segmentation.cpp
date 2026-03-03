#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "segment_anything_3/prepost.cuh"
#include "segment_anything_3/sam3.cuh"

namespace {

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
  std::vector<cv::Mat> masks = sam3.instance_segmentation(image);
  std::cout << "Number of instance masks: " << masks.size() << std::endl;

  // Overlay all masks on the same image using the palette from prepost.cuh
  const float overlay_alpha = 0.45f;
  cv::Mat overlay = image.clone();
  const int n_colors = static_cast<int>(colpal.size());
  for (size_t i = 0; i < masks.size(); ++i) {
    const float3 &c = colpal[i % n_colors]; // colpal is RGB (x,y,z)
    cv::Mat &mask = masks[i];
    for (int y = 0; y < overlay.rows; ++y) {
      const uint8_t *m = mask.ptr<uint8_t>(y);
      cv::Vec3b *row = overlay.ptr<cv::Vec3b>(y);
      for (int x = 0; x < overlay.cols; ++x) {
        if (m[x] > 0) {
          cv::Vec3b &p = row[x];
          p[0] = cv::saturate_cast<uchar>(overlay_alpha * c.z +
                                          (1.f - overlay_alpha) * p[0]);
          p[1] = cv::saturate_cast<uchar>(overlay_alpha * c.y +
                                          (1.f - overlay_alpha) * p[1]);
          p[2] = cv::saturate_cast<uchar>(overlay_alpha * c.x +
                                          (1.f - overlay_alpha) * p[2]);
        }
      }
    }
  }

  cv::imshow("Instance segmentation", overlay);
  cv::waitKey(0);
  cv::destroyAllWindows();
  return 0;
}
