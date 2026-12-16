#include "sam3_pcs.cuh"
#include "sam3_tracker.cuh"
#include <cstdlib>
#include <gtest/gtest.h>

TEST(Sam3Prompts, RejectsInvalidClickLabels) {
  const cv::Size size(100, 100);
  const cv::Point2f point(12, 34);
  EXPECT_THROW(SAM3TrackerPointsInput(point, size, -1), std::invalid_argument);
  const std::vector<std::vector<cv::Point2f>> points{{point}, {point, point}};
  EXPECT_THROW(SAM3TrackerPointsInput(points, {{0}, {1, 2}}, size),
               std::invalid_argument);
  const SAM3TrackerPointsInput valid(points, {{1}, {1, 0}}, size);
  EXPECT_EQ(valid.labels(), (std::vector<int64_t>{1, 1, 1, 0}));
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

  // Pre-tokenized CLIP "cat" keeps this test independent of Rust and Python.
  SAM3Prompt prompt;
  prompt.input_ids.fill(49407);
  prompt.input_ids[0] = 49406;
  prompt.input_ids[1] = 2368;
  std::fill_n(prompt.attention_mask.begin(), 3, 1);
  auto image = cv::imread(DEFAULT_IMAGE_PATH);
  cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
  SAM3PCS model(plan, .5f);
  SAM3TrackerPoints tracker(refine, .5f);
  ASSERT_TRUE(tracker.is_refinement());
  const auto items = model.instances(image, prompt);
  ASSERT_FALSE(items.empty());
  cv::Mat merged = cv::Mat::zeros(image.size(), CV_8UC1);
  size_t area = 0;
  for (const auto &item : items) {
    EXPECT_GT(item.score, .5f);
    EXPECT_LE(item.score, 1.f);
    EXPECT_EQ(item.mask.size(), item.bbox.size());
    if (!item.mask.empty()) {
      area += cv::countNonZero(item.mask);
      merged(item.bbox) |= item.mask;
    }
  }
  EXPECT_GT(area, cv::countNonZero(merged));
  auto [mask, count] = model.segment(image, prompt);
  EXPECT_EQ(count, items.size());
  EXPECT_EQ(cv::countNonZero(mask != merged), 0);
  EXPECT_TRUE(model.instances(image, prompt, 1.f).empty());
  SAM3TrackerPointsInput clicks(cv::Point2f(250, 230), image.size());
  auto result = tracker.interactive_segmentation(image, clicks, mask);
  EXPECT_GT(cv::countNonZero(result), 0);
  EXPECT_EQ(result.size(), image.size());
  EXPECT_EQ(model.segment(image, prompt).second, count);
}
