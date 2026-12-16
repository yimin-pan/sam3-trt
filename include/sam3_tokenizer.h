#pragma once

#include "sam3_prompt.h"

#include <memory>
#include <string>

namespace tokenizers {
class Tokenizer;
}

// Load the exported tokenizer.json once and encode each UTF-8 prompt at runtime.
class SAM3Tokenizer {
public:
  explicit SAM3Tokenizer(const std::string &path);
  ~SAM3Tokenizer();
  SAM3Prompt encode(const std::string &text) const;

private:
  std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
  int64_t bos_, eos_;
};
