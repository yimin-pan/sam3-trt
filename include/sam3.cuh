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

struct SAM3Prompt {
  std::vector<int64_t> input_ids;
  std::vector<int64_t> attention_mask;
  std::string prompt;

  SAM3Prompt(const std::string &file_path) {
    prompt = std::filesystem::path(file_path).stem().string();
    std::ifstream in(file_path);
    if (!in)
      throw std::runtime_error("SAM3Prompt: cannot open " + file_path);

    auto read_int64_line = [](std::istream &is) -> std::vector<int64_t> {
      std::string line;
      if (!std::getline(is, line))
        throw std::runtime_error("SAM3Prompt: expected a line of integers");
      std::vector<int64_t> out;
      std::istringstream line_in(line);
      int64_t v;
      while (line_in >> v)
        out.push_back(v);
      if (out.empty())
        throw std::runtime_error("SAM3Prompt: empty integer line");
      return out;
    };

    input_ids = read_int64_line(in);
    attention_mask = read_int64_line(in);
    if (input_ids.size() != SAM3_PROMPT_EMBEDDING_DIM)
      throw std::runtime_error("SAM3Prompt: input_ids length must be " +
                               std::to_string(SAM3_PROMPT_EMBEDDING_DIM));
    if (attention_mask.size() != SAM3_PROMPT_EMBEDDING_DIM)
      throw std::runtime_error("SAM3Prompt: attention_mask length must be " +
                               std::to_string(SAM3_PROMPT_EMBEDDING_DIM));
  }
};

class SAM3_API SAM3 {
public:
  SAM3(const std::string &engine_path, float score_threshold = 0.5f,
       float mask_threshold = 0.5f);
  ~SAM3();
  cv::Mat instance_segmentation(const cv::Mat &input, const SAM3Prompt &prompt);
  cv::Mat semantic_segmentation(const cv::Mat &input, const SAM3Prompt &prompt);

private:
  void allocate_io_buffers_();
  void load_engine_();
  void ensure_image_buffers_(int height, int width, int channels);
  void pin_image_buffers_(int height, int width, int channels);
  void unpin_image_buffers_();
  void set_prompt(const SAM3Prompt &prompt);

  const float mask_threshold_, score_threshold_;
  size_t pinned_image_witdth_{0}, pinned_image_height_{0},
      pinned_image_channels_{3}, pinned_image_bytes_{0};
  uint8_t *pinned_image_host_ptr_{nullptr}, *pinned_image_device_ptr_{nullptr};
  std::string prompt_;

  // cuda variables
  bool is_zerocopy_;
  cudaStream_t sam3_stream_;
  dim3 bsize_ = {16, 16, 1};
  dim3 gsize_;

  // trt variables
  std::map<std::string, void *> trt_input_buffers_map_, trt_output_buffers_map_,
      trt_host_buffers_map_;
  const std::string engine_path_;
  std::unique_ptr<nvinfer1::IRuntime> trt_runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> trt_engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> trt_ctx_;
};
