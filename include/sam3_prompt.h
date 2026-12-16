#pragma once

#include <array>
#include <cstdint>

struct SAM3Prompt {
  static constexpr int length = 32;
  std::array<int64_t, length> input_ids{};
  std::array<int64_t, length> attention_mask{};
};
