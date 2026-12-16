#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

struct SAM3Size {
  int width, height;
};

struct SAM3Rect {
  int x, y, width, height;
};

struct SAM3Point {
  float x, y;
};

// Borrowed interleaved bytes. The caller owns the rows until inference returns.
// A zero stride selects packed rows. Default construction represents no prior.
template <int Channels> struct SAM3ImageView {
  static_assert(Channels > 0);
  const uint8_t *const data = nullptr;
  const int width = 0, height = 0;
  const size_t stride = 0;

  SAM3ImageView() = default;
  SAM3ImageView(const uint8_t *pixels, int w, int h, size_t row_stride = 0)
      : data(pixels), width(w), height(h),
        stride(row_stride ? row_stride : size_t(w) * Channels) {
    // CUDA pixel indices use signed integers.
    if (!data || w <= 0 || h <= 0 || w > INT_MAX / Channels / h ||
        stride < size_t(w) * Channels || stride > SIZE_MAX / h)
      throw std::invalid_argument(
          "Invalid image pointer, dimensions or row stride");
  }

  bool empty() const { return data == nullptr; }
  SAM3Size size() const { return {width, height}; }
  const uint8_t *row(int y) const { return data + size_t(y) * stride; }

  void copy_to(uint8_t *dst) const {
    if (empty() || !dst)
      throw std::invalid_argument(
          "Cannot copy an image from or to a null pointer");
    const size_t bytes = size_t(width) * Channels;
    if (stride == bytes) {
      std::memcpy(dst, data, bytes * height);
    } else {
      for (int y = 0; y < height; ++y)
        std::memcpy(dst + size_t(y) * bytes, row(y), bytes);
    }
  }
};

using SAM3RGBView = SAM3ImageView<3>;
using SAM3MaskView = SAM3ImageView<1>;

// Owning, tightly packed single-channel mask or label map.
struct SAM3Mask {
  int width = 0, height = 0;
  std::vector<uint8_t> pixels;

  SAM3Mask() = default;
  explicit SAM3Mask(SAM3Size size) : width(size.width), height(size.height) {
    if (width <= 0 || height <= 0 || width > INT_MAX / height)
      throw std::invalid_argument("Invalid mask dimensions");
    pixels.resize(size_t(width) * height);
  }
  bool empty() const { return pixels.empty(); }
  SAM3MaskView view() const {
    return empty() ? SAM3MaskView{}
                   : SAM3MaskView{pixels.data(), width, height};
  }
};
