#pragma once

#include "sam3.cuh"
#include "sam3_prompt.h"

#include <optional>

struct SAM3Instance {
  SAM3Rect bbox;
  SAM3Mask mask; // Independent binary crop, 0/255. Empty for no foreground.
  float score;
};

class SAM3_API SAM3PCS : public SAM3 {
public:
  SAM3PCS(const std::string &engine_path, float score_threshold = 0.3f,
          float mask_threshold = 0.5f, const std::string &encoder_path = {});
  ~SAM3PCS();

  // Overlaps are preserved. A per-call threshold leaves the default unchanged.
  std::vector<SAM3Instance> instances(const SAM3RGBView &input,
                                      const SAM3Prompt &prompt,
                                      std::optional<float> threshold = {});
  std::vector<std::vector<SAM3Instance>>
  instances_many(const SAM3RGBView &input,
                 const std::vector<SAM3Prompt> &prompts,
                 std::optional<float> threshold = {});
  std::pair<SAM3Mask, int> segment(const SAM3RGBView &input,
                                   const SAM3Prompt &prompt,
                                   std::optional<float> threshold = {});

  SAM3Mask instance_segmentation(const SAM3RGBView &input,
                                 const SAM3Prompt &prompt);
  SAM3Mask semantic_segmentation(const SAM3RGBView &input,
                                 const SAM3Prompt &prompt);

private:
  class ImageEncoder;
  void prepare_image(const SAM3RGBView &input);
  void set_prompt(const SAM3Prompt &prompt);
  void predict(const SAM3Prompt &prompt);
  std::vector<std::pair<int, float>> detections(float threshold);
  std::vector<SAM3Instance> extract(SAM3Size size, float threshold);
  const float mask_threshold_, score_threshold_;
  std::optional<SAM3Prompt> cached_prompt_;
  std::unique_ptr<ImageEncoder> encoder_;
};
