#pragma once

#include "sam3.cuh"
#include "sam3_prompt.h"

#include <optional>

class SAM3_API SAM3PCS : public SAM3 {
public:
  SAM3PCS(const std::string &engine_path, float score_threshold = 0.3f,
          float mask_threshold = 0.5f);
  ~SAM3PCS();
  cv::Mat instance_segmentation(const cv::Mat &input, const SAM3Prompt &prompt);
  cv::Mat semantic_segmentation(const cv::Mat &input, const SAM3Prompt &prompt);

private:
  void set_prompt(const SAM3Prompt &prompt);

  const float mask_threshold_, score_threshold_;
  std::optional<SAM3Prompt> cached_prompt_;
};
