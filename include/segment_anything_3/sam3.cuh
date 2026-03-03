#pragma once

#include <map>
#include <sstream>

#if defined(_WIN32) || defined(_WIN64)
#  if defined(SAM3_TRT_EXPORTS)
#    define SAM3_API __declspec(dllexport)
#  else
#    define SAM3_API __declspec(dllimport)
#  endif
#else
#  define SAM3_API
#endif

#include <filesystem>
#include <fstream>

#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "cuda_runtime.h"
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

#define BATCH_SIZE 1
#define BATCH_IDX 0

const static std::map<nvinfer1::DataType, size_t> NV_DTYPE_TO_SIZE = {
    {nvinfer1::DataType::kFLOAT, 4},
    {nvinfer1::DataType::kHALF, 2},
    {nvinfer1::DataType::kINT8, 1},
    {nvinfer1::DataType::kINT32, 4},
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

class SAM3_API SAM3 {
public:

  SAM3(const std::string &engine_path, float score_threshold = 0.5f, float mask_threshold = 0.5f);
  ~SAM3();
  cv::Mat instance_segmentation(const cv::Mat &input);
  cv::Mat semantic_segmentation(const cv::Mat &input);

private:
  void allocate_io_buffers_();
  void load_engine_();
  void ensure_opencv_buffers_(int height, int width);
  void pin_opencv_matrices_(int height, int width);
  void unpin_opencv_matrices_();

  const float mask_threshold_, score_threshold_;

  bool is_zerocopy_;
  cudaStream_t sam3_stream_;
  dim3 bsize_ = {16, 16, 1};
  dim3 gsize_;
  size_t sam3_input_w_, sam3_input_h_, opencv_inbytes_;

  std::vector<void *> io_host_buffers_, input_gpu_, output_gpu_;
  uint8_t *host_input_{nullptr};  // Pinned host buffer (zerocopy: mapped; dGPU: pinned for H2D)
  int input_width_{0}, input_height_{0};
  uint8_t *input_ptr_{nullptr};   // Device view: zerocopy = host_input_; dGPU = opencv_input_
  void *opencv_input_{nullptr};   // Device buffer on dGPU only

  const std::string engine_path_;
  std::unique_ptr<nvinfer1::IRuntime> trt_runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> trt_engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> trt_ctx_;
};
