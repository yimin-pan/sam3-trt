#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "sam3_pcs.cuh"
#include "utils.h"

int main(int argc, char **argv) {
  const std::string image_path =
      (argc >= 2) ? std::string(argv[1]) : DEFAULT_IMAGE_PATH;
  std::string sam3_trt_path =
      (argc >= 3) ? std::string(argv[2]) : SAM3_DEFAULT_PLAN_PATH;
  std::string sam3_prompt_path =
      (argc >= 4) ? std::string(argv[3]) : SAM3_DEFAULT_PROMPT_PATH;

  // Load image
  std::cout << "Loading image: " << image_path << std::endl;
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load image: " << image_path << std::endl;
    segment_anything_3::print_usage(argv[0]);
    return 1;
  }

  // Load engine
  std::cout << "Loading engine: " << sam3_trt_path << std::endl;
  SAM3PCS sam3(sam3_trt_path);

  // load prompt
  std::cout << "Loading prompt: " << sam3_prompt_path << std::endl;
  SAM3Prompt prompt(sam3_prompt_path);

  // Run inference
  cv::Mat semantic_vis = sam3.semantic_segmentation(image, prompt);

  // Overlay mask with image
  const float overlay_alpha = 0.45f;
  const cv::Vec3b overlay_color = {0, 255, 0};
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
}
