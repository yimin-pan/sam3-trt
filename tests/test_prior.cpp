#include "mask_prior.h"

#include <gtest/gtest.h>

// Byte values from the original area resize, before conversion to logits.
static void check_prior(SAM3MaskView mask, SAM3Size output,
                        std::initializer_list<int> expected) {
  const auto logits = sam3_mask_logits(mask, output);
  ASSERT_EQ(logits.size(), expected.size());
  size_t i = 0;
  // convertTo uses float scale and may fuse the multiply and offset.
  for (int value : expected) {
    EXPECT_NEAR(logits[i], value * (16.0 / 255) - 8, 2.e-6) << "pixel " << i;
    ++i;
  }
}

TEST(Sam3Prior, MissingPriorIsDifferentFromAnEmptyForeground) {
  EXPECT_EQ(sam3_mask_logits({}, {2, 2}), std::vector<float>(4, 0.f));
  const uint8_t zero = 0;
  check_prior({&zero, 1, 1}, {2, 2}, {0, 0, 0, 0});
  EXPECT_THROW(sam3_mask_logits({}, {0, 2}), std::invalid_argument);
}

TEST(Sam3Prior, BinarizesBeforeResizingAndSkipsRowPadding) {
  const uint8_t pixels[] = {0, 1, 0, 99, 255, 0, 7, 99};
  const SAM3MaskView mask{pixels, 3, 2, 4};
  check_prior(mask, {3, 2}, {0, 255, 0, 255, 0, 255});
  check_prior(mask, {1, 1}, {128});
  check_prior(
      mask, {5, 3},
      {0, 85, 255, 85, 0, 128, 127, 128, 127, 128, 255, 170, 0, 170, 255});
}

TEST(Sam3Prior, FractionalAndMixedScaleFactors) {
  const uint8_t pixels[] = {0, 1, 0, 1, 1, 255, 0, 1, 1, 0, 0, 1, 0, 0, 1};
  check_prior({pixels, 5, 3}, {3, 2}, {119, 136, 204, 119, 102, 136});
  check_prior({pixels, 5, 2}, {2, 3}, {153, 204, 127, 229, 102, 255});
  // The fourth result is exactly 212.5 before byte rounding.
  const uint8_t strip[] = {1, 1, 0, 1, 0, 0, 0, 0, 0,
                           1, 0, 1, 1, 1, 0, 0, 0, 1};
  check_prior({strip, 1, 18}, {1, 5}, {184, 28, 71, 212, 71});
}
