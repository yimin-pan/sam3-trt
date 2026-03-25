#pragma once

#define SAM3_PROMPT_EMBEDDING_DIM 32

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sam3.cuh"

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
  std::string prompt_;
};
