#pragma once

#include "sam3_image.h"

#include <opencv2/imgproc.hpp>

inline std::vector<float> sam3_mask_logits(const SAM3MaskView &prior,
                                           SAM3Size output) {
  if (output.width <= 0 || output.height <= 0 ||
      output.width > INT_MAX / output.height)
    throw std::invalid_argument("Invalid prior grid dimensions");
  std::vector<float> logits(size_t(output.width) * output.height);
  if (prior.empty())
    return logits;

  // OpenCV's external buffer constructor takes void*, even for read-only input.
  const cv::Mat mask(prior.height, prior.width, CV_8UC1,
                     const_cast<uint8_t *>(prior.data), prior.stride);
  cv::Mat binary, resized;
  cv::compare(mask, 0, binary, cv::CMP_NE);
  cv::resize(binary, resized, {output.width, output.height}, 0, 0, cv::INTER_AREA);
  cv::Mat scores(output.height, output.width, CV_32F, logits.data());
  resized.convertTo(scores, CV_32F, 16.0 / 255.0, -8.0);
  return logits;
}
