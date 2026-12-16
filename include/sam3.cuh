#pragma once

#if defined(_WIN32) || defined(_WIN64)
#if defined(SAM3_TRT_EXPORTS)
#define SAM3_API __declspec(dllexport)
#else
#define SAM3_API __declspec(dllimport)
#endif
#else
#define SAM3_API
#endif

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/opencv.hpp>

#include "prepost.cuh"

#if defined(__GNUC__) || defined(__clang__)
#define SAM3_UNUSED __attribute__((unused))
#else
#define SAM3_UNUSED
#endif
static SAM3_UNUSED void cuda_check(cudaError_t err, const char *msg) {
  if (err != cudaSuccess) {
    std::stringstream ss;
    ss << "Error in " << msg << ": " << cudaGetErrorString(err);
    throw std::runtime_error(ss.str());
  }
}

const static std::map<nvinfer1::DataType, size_t> NV_DTYPE_TO_SIZE = {
    {nvinfer1::DataType::kFLOAT, 4}, {nvinfer1::DataType::kHALF, 2},
    {nvinfer1::DataType::kINT8, 1},  {nvinfer1::DataType::kINT32, 4},
    {nvinfer1::DataType::kINT64, 8}, {nvinfer1::DataType::kBOOL, 1},
};

class TRTLogger : public nvinfer1::ILogger {
public:
  void log(nvinfer1::ILogger::Severity severity,
           const char *msg) noexcept override {
    if (severity <= nvinfer1::ILogger::Severity::kWARNING) {
      std::cout << "\033[1;35m [TRT] " << msg << "\033[0m\n";
    }
  }
};
inline TRTLogger trt_logger{};

class SAM3 {
public:
  explicit SAM3(const std::string &engine_path);
  virtual ~SAM3();

protected:
  enum class Plan { Generic, PCS, Encoder, Decoder, Boxes, Points };
  SAM3(const std::string &engine_path, Plan plan, const SAM3 *consumer = nullptr);
  void validate_plan_(Plan plan) const;
  void allocate_io_buffers_(const SAM3 *consumer);
  void release_buffers_() noexcept;
  void upload_input_(const char *name, const void *src, size_t bytes);
  void load_engine_();
  void ensure_image_buffers_(int height, int width, int channels);
  void pin_image_buffers_(int height, int width, int channels);
  void unpin_image_buffers_() noexcept;
  void preprocess_input_image_(const cv::Mat &input_image);

  virtual size_t tensor_nbytes_(const std::string &name, const nvinfer1::Dims &dims,
                                size_t dtype_bytes) const;

  size_t pinned_image_witdth_{0}, pinned_image_height_{0},
      pinned_image_channels_{3}, pinned_image_bytes_{0};
  uint8_t *pinned_image_host_ptr_{nullptr}, *pinned_image_device_ptr_{nullptr};

  bool is_zerocopy_;
  cudaStream_t sam3_stream_;
  dim3 bsize_ = {16, 16, 1};
  dim3 gsize_;

  std::map<std::string, void *> trt_input_buffers_map_, trt_output_buffers_map_,
      trt_host_buffers_map_;
  std::map<std::string, nvinfer1::Dims> trt_input_dims_map_;
  bool is_tracker_engine_{false};
  const std::string engine_path_;
  std::unique_ptr<nvinfer1::IRuntime> trt_runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> trt_engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> trt_ctx_;
};
