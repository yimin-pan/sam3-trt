#include "sam3_pcs.cuh"
#include "sam3_tracker.cuh"

#include <algorithm>
#include <cstdlib>
#include <gtest/gtest.h>

TEST(Sam3Image, CopiesPackedPixelsAndSkipsPadding) {
  const uint8_t rows[] = {1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12};
  std::vector<uint8_t> dst(12);
  SAM3RGBView(rows, 2, 2, 8).copy_to(dst.data());
  EXPECT_EQ(dst, (std::vector<uint8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
  std::vector<uint8_t> copy(12);
  SAM3RGBView(dst.data(), 2, 2).copy_to(copy.data());
  EXPECT_EQ(copy, dst);
  EXPECT_THROW(SAM3RGBView(rows, 2, 2, 5), std::invalid_argument);
  EXPECT_THROW(SAM3RGBView(nullptr, 1, 1), std::invalid_argument);
  EXPECT_THROW(SAM3RGBView(rows, 1, 0), std::invalid_argument);
  EXPECT_THROW(SAM3RGBView(rows, INT_MAX, 2), std::invalid_argument);
  EXPECT_THROW(SAM3RGBView{}.copy_to(dst.data()), std::invalid_argument);
}

TEST(Sam3Image, MaskOwnsItsPixels) {
  SAM3Mask mask({3, 2});
  mask.pixels[5] = 255;
  auto copy = mask;
  mask.pixels[5] = 0;
  EXPECT_EQ(copy.view().row(1)[2], 255);
  EXPECT_EQ(copy.view().stride, 3u);
  EXPECT_TRUE(SAM3Mask{}.view().empty());
}

TEST(Sam3Prompts, ScalesPreviewCoordinatesAndPadsClicks) {
  const SAM3Size size{504, 252};
  const SAM3TrackerBoxInput box(SAM3Rect{10, 12, 30, 20}, size);
  const SAM3TrackerBoxInput xyxy(std::vector<float>{10, 12, 40, 32}, 504, 252);
  EXPECT_EQ(box.boxes(), xyxy.boxes());
  EXPECT_EQ(box.boxes(), (std::vector<float>{20, 48, 80, 128}));
  const std::vector<std::vector<SAM3Point>> clicks{{{1.5f, 2}},
                                                   {{10, 11}, {12, 13}}};
  const SAM3TrackerPointsInput points(clicks, {{1}, {1, 0}}, size);
  EXPECT_EQ(points.points(), (std::vector<float>{3, 8, 3, 8, 20, 44, 24, 52}));
  EXPECT_EQ(points.labels(), (std::vector<int64_t>{1, 1, 1, 0}));
  EXPECT_THROW(SAM3TrackerBoxInput(SAM3Rect{1, 2, 3, 4}, {-1, 20}),
               std::invalid_argument);
  EXPECT_THROW(SAM3TrackerPointsInput(SAM3Point{1, 2}, {10, -2}),
               std::invalid_argument);
}

TEST(Sam3Prompts, RejectsInvalidClickLabels) {
  const SAM3Size size{100, 100};
  const SAM3Point point{12, 34};
  EXPECT_THROW(SAM3TrackerPointsInput(point, size, -1), std::invalid_argument);
  const std::vector<std::vector<SAM3Point>> points{{point}, {point, point}};
  EXPECT_THROW(SAM3TrackerPointsInput(points, {{0}, {1, 2}}, size),
               std::invalid_argument);
}

TEST(Sam3Runtime, ValidatesPointAndBoxContractsAtConstruction) {
  const char *points = std::getenv("SAM3_POINTS_PLAN");
  if (!points)
    GTEST_SKIP() << "Set SAM3_POINTS_PLAN for the GPU test";
  EXPECT_FALSE(SAM3TrackerPoints(points).is_refinement());
  EXPECT_THROW((void)SAM3TrackerBox(points), std::runtime_error);
}

TEST(Sam3Runtime, ScoresOverlapAndRefinement) {
  const char *plan = std::getenv("SAM3_PLAN");
  const char *refine = std::getenv("SAM3_REFINE_PLAN");
  if (!plan || !refine)
    GTEST_SKIP() << "Set SAM3_PLAN and SAM3_REFINE_PLAN for the GPU test";

  // A red square and the corresponding CLIP tokens need no image or tokenizer
  // library.
  constexpr int w = 320, h = 256;
  std::vector<uint8_t> pixels(w * h * 3);
  for (int y = 64; y < 192; ++y)
    for (int x = 96; x < 224; ++x)
      pixels[(y * w + x) * 3] = 255;
  const SAM3RGBView image{pixels.data(), w, h};
  SAM3Prompt prompt;
  prompt.input_ids.fill(49407);
  prompt.input_ids[0] = 49406;
  prompt.input_ids[1] = 736;
  prompt.input_ids[2] = 3999;
  std::fill_n(prompt.attention_mask.begin(), 4, 1);
  SAM3PCS model(plan, 0.f);
  SAM3TrackerPoints tracker(refine, .5f);
  ASSERT_TRUE(tracker.is_refinement());
  const auto items = model.instances(image, prompt);
  ASSERT_FALSE(items.empty());
  SAM3Mask merged(image.size());
  size_t area = 0;
  for (const auto &item : items) {
    EXPECT_GT(item.score, 0.f);
    EXPECT_LE(item.score, 1.f);
    const auto &box = item.bbox;
    ASSERT_EQ(item.mask.width, box.width);
    ASSERT_EQ(item.mask.height, box.height);
    ASSERT_GE(box.x, 0);
    ASSERT_GE(box.y, 0);
    ASSERT_LE(box.x + box.width, w);
    ASSERT_LE(box.y + box.height, h);
    area += std::count(item.mask.pixels.begin(), item.mask.pixels.end(), 255);
    for (int y = 0; y < box.height; ++y)
      for (int x = 0; x < box.width; ++x)
        merged.pixels[(y + box.y) * w + x + box.x] |=
            item.mask.pixels[y * box.width + x];
  }
  EXPECT_GT(area, std::count(merged.pixels.begin(), merged.pixels.end(), 255));
  auto [mask, count] = model.segment(image, prompt);
  EXPECT_EQ(count, items.size());
  EXPECT_EQ(mask.pixels, merged.pixels);
  EXPECT_TRUE(model.instances(image, prompt, 1.f).empty());
  auto [empty, zero] = model.segment(image, prompt, 1.f);
  EXPECT_EQ(zero, 0);
  EXPECT_EQ(std::count(empty.pixels.begin(), empty.pixels.end(), 0), w * h);
  SAM3TrackerPointsInput clicks(SAM3Point{160, 128}, image.size());
  auto result = tracker.interactive_segmentation(image, clicks, mask.view());
  EXPECT_GT(std::count(result.pixels.begin(), result.pixels.end(), 255), 0);
  EXPECT_EQ(result.width, w);
  EXPECT_EQ(result.height, h);
  EXPECT_EQ(model.segment(image, prompt).second, count);
}
