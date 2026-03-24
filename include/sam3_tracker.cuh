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

#define SAM3_PROMPT_EMBEDDING_DIM 32

#include <filesystem>
#include <fstream>
#include <map>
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
#include "sam3_tracker_input.h"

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

#define BATCH_SIZE 1
#define BATCH_IDX 0

const static std::map<nvinfer1::DataType, size_t> NV_DTYPE_TO_SIZE = {
    {nvinfer1::DataType::kFLOAT, 4}, {nvinfer1::DataType::kHALF, 2},
    {nvinfer1::DataType::kINT8, 1},  {nvinfer1::DataType::kINT32, 4},
    {nvinfer1::DataType::kINT64, 8},
};

class TRTLogger : public nvinfer1::ILogger {
public:
  void log(nvinfer1::ILogger::Severity severity,
           const char *msg) noexcept override {
    if (severity <= nvinfer1::ILogger::Severity::kVERBOSE) {
      std::cout << "\033[1;35m [TRT] " << msg << "\033[0m\n";
    }
  }
};
inline TRTLogger trt_logger{};

class SAM3_API SAM3Tracker {
public:
  SAM3Tracker(const std::string &engine_path, float mask_threshold = 0.3f);
  ~SAM3Tracker();
  cv::Mat interactive_segmentation(const cv::Mat &input,
                                   const SAM3TrackerInteractiveSpec &spec);
  cv::Mat interactive_segmentation(const cv::Mat &input,
                                   const SAM3TrackerBoxInput &box_input);
  cv::Mat interactive_segmentation(const cv::Mat &input,
                                   const SAM3TrackerPointsInput &points_input);
  cv::Mat interactive_segmentation(const cv::Mat &input,
                                   const SAM3TrackerBoxInput &box_input,
                                   const SAM3TrackerPointsInput &points_input);

private:
  void allocate_io_buffers_();
  void load_engine_();
  void ensure_image_buffers_(int height, int width, int channels);
  void pin_image_buffers_(int height, int width, int channels);
  void unpin_image_buffers_();
  void set_tracker_input_(const SAM3TrackerBoxInput &box_input,
                          const SAM3TrackerPointsInput &points_input);

  const float mask_threshold_;
  size_t pinned_image_witdth_{0}, pinned_image_height_{0},
      pinned_image_channels_{3}, pinned_image_bytes_{0};
  uint8_t *pinned_image_host_ptr_{nullptr}, *pinned_image_device_ptr_{nullptr};

  // cuda variables
  bool is_zerocopy_;
  cudaStream_t sam3_stream_;
  dim3 bsize_ = {16, 16, 1};
  dim3 gsize_;

  // trt variables
  std::map<std::string, std::string> trt_names_map_;
  std::map<std::string, void *> trt_input_buffers_map_, trt_output_buffers_map_,
      trt_host_buffers_map_;
  std::map<std::string, nvinfer1::Dims> trt_input_dims_map_;
  const std::string engine_path_;
  std::unique_ptr<nvinfer1::IRuntime> trt_runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> trt_engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> trt_ctx_;
};
