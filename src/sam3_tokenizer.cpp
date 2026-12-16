#include "sam3_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <tokenizers_cpp.h>

SAM3Tokenizer::SAM3Tokenizer(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("Cannot open tokenizer " + path);
  std::string json{std::istreambuf_iterator<char>(file), {}};
  tokenizer_ = tokenizers::Tokenizer::FromBlobJSON(json);
  bos_ = tokenizer_->TokenToId("<|startoftext|>");
  eos_ = tokenizer_->TokenToId("<|endoftext|>");
  if (bos_ < 0 || eos_ < 0)
    throw std::runtime_error("Expected the SAM 3 CLIP tokenizer");
}

SAM3Tokenizer::~SAM3Tokenizer() = default;

SAM3Prompt SAM3Tokenizer::encode(const std::string &text) const {
  // Encode omits special tokens. Only the first EOS is attended, the rest pad.
  const auto tokens = tokenizer_->Encode(text);
  if (tokens.empty() || tokens.size() > SAM3Prompt::length - 2)
    throw std::invalid_argument("Expected 1 to 30 text tokens");

  SAM3Prompt prompt;
  prompt.input_ids.fill(eos_);
  prompt.input_ids.front() = bos_;
  std::copy(tokens.begin(), tokens.end(), prompt.input_ids.begin() + 1);
  std::fill_n(prompt.attention_mask.begin(), tokens.size() + 2, 1);
  return prompt;
}
