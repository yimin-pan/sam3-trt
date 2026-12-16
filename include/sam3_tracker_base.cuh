#pragma once

#include "sam3.cuh"

class SAM3TrackerBase : public SAM3 {
public:
  SAM3TrackerBase(const std::string &engine_path, float mask_threshold = 0.3f);
  virtual ~SAM3TrackerBase();

protected:
  SAM3TrackerBase(const std::string &engine_path, float mask_threshold, Plan plan);
  SAM3Mask inference(const SAM3RGBView &input_image, size_t n_objects);

  const float mask_threshold_;
};
