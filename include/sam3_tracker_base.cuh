#pragma once

#include "sam3.cuh"

class SAM3TrackerBase : public SAM3 {
public:
  SAM3TrackerBase(const std::string &engine_path, float mask_threshold = 0.3f);
  virtual ~SAM3TrackerBase();

protected:
  size_t tensor_nbytes_(const std::string &name, const nvinfer1::Dims &dims,
                        size_t dtype_bytes) const override;
  cv::Mat inference(const cv::Mat &input_image, size_t n_objects);

  const float mask_threshold_;
};
