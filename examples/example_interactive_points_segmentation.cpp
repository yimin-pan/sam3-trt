#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "sam3_tracker.cuh"

namespace {

const std::vector<cv::Vec3b> kPalette = {
    {118, 185, 0}, {0, 159, 230},   {233, 180, 86},  {66, 228, 240},
    {178, 114, 0}, {0, 94, 213},    {167, 121, 204}, {115, 158, 0},
    {189, 76, 45}, {40, 89, 177},   {117, 62, 128},  {164, 160, 52},
    {87, 87, 87},  {60, 75, 233},   {84, 186, 60},   {13, 194, 244},
    {139, 61, 72}, {180, 105, 255}, {209, 206, 0},   {45, 82, 160},
};

struct UiState {
  cv::Mat base;
  cv::Mat display;
  cv::Size image_size;
  std::vector<std::vector<cv::Point2f>> committed_pts;
  std::vector<std::vector<int64_t>> committed_lbl;
  std::vector<cv::Point2f> current_pts;
  std::vector<int64_t> current_lbl;
  cv::Mat last_labels;
};

void draw_help(cv::Mat &img) {
  const char *lines[] = {
      "Left click= positive point. Right click= negative point",
      "Enter: finish object, run inference",
      "R: reset",
      "Q / Esc: quit the program",
  };
  int y = 22;
  for (const char *s : lines) {
    cv::putText(img, s, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 255, 255},
                1, cv::LINE_AA);
    y += 20;
  }
}

void draw_mask_overlay(cv::Mat &overlay_bgr, const cv::Mat &label_u8,
                       float alpha) {
  const int n_colors = static_cast<int>(kPalette.size());
  for (int y = 0; y < label_u8.rows; ++y) {
    const uint8_t *lb = label_u8.ptr<uint8_t>(y);
    cv::Vec3b *row = overlay_bgr.ptr<cv::Vec3b>(y);
    for (int x = 0; x < label_u8.cols; ++x) {
      const uint8_t id = lb[x];
      if (id == 0)
        continue;
      const cv::Vec3b &c = kPalette[(id - 1) % n_colors];
      cv::Vec3b &p = row[x];
      p[0] = cv::saturate_cast<uchar>(alpha * c[0] + (1.f - alpha) * p[0]);
      p[1] = cv::saturate_cast<uchar>(alpha * c[1] + (1.f - alpha) * p[1]);
      p[2] = cv::saturate_cast<uchar>(alpha * c[2] + (1.f - alpha) * p[2]);
    }
  }
}

void redraw(UiState *s) {
  s->display = s->base.clone();
  if (!s->last_labels.empty())
    draw_mask_overlay(s->display, s->last_labels, 0.45f);
  const int n_colors = static_cast<int>(kPalette.size());
  for (size_t o = 0; o < s->committed_pts.size(); ++o) {
    const cv::Vec3b col = kPalette[o % n_colors];
    for (size_t i = 0; i < s->committed_pts[o].size(); ++i) {
      const auto &pt = s->committed_pts[o][i];
      const int64_t lb = s->committed_lbl[o][i];
      if (lb == 1) {
        cv::circle(s->display, pt, 4, col, -1, cv::LINE_AA);
      } else {
        cv::circle(s->display, pt, 6, {0, 0, 0}, 2, cv::LINE_AA);
        cv::line(s->display,
                 {static_cast<int>(pt.x) - 4, static_cast<int>(pt.y)},
                 {static_cast<int>(pt.x) + 4, static_cast<int>(pt.y)},
                 {255, 255, 0}, 2, cv::LINE_AA);
      }
    }
  }
  for (size_t i = 0; i < s->current_pts.size(); ++i) {
    const auto &pt = s->current_pts[i];
    const int64_t lb = s->current_lbl[i];
    cv::circle(s->display, pt, 7, {0, 0, 0}, 2, cv::LINE_AA);
    if (lb == 1) {
      cv::circle(s->display, pt, 4, {0, 0, 255}, -1, cv::LINE_AA);
    } else {
      cv::line(s->display, {static_cast<int>(pt.x) - 4, static_cast<int>(pt.y)},
               {static_cast<int>(pt.x) + 4, static_cast<int>(pt.y)},
               {255, 255, 0}, 2, cv::LINE_AA);
    }
  }
  draw_help(s->display);
}

void on_mouse(int event, int x, int y, int, void *userdata) {
  auto *s = static_cast<UiState *>(userdata);
  int64_t label = -1;
  if (event == cv::EVENT_LBUTTONDOWN) {
    label = 1;
  } else if (event == cv::EVENT_RBUTTONDOWN) {
    label = 0;
  } else {
    return;
  }
  s->current_pts.emplace_back(static_cast<float>(x), static_cast<float>(y));
  s->current_lbl.push_back(label);
  redraw(s);
  cv::imshow("Interactive points segmentation", s->display);
}

} // namespace

int main(int argc, char **argv) {
  const std::string image_path =
      (argc >= 2) ? std::string(argv[1]) : DEFAULT_IMAGE_PATH;
  const std::string engine_path = (argc >= 3)
                                      ? std::string(argv[2])
                                      : SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH;

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load: " << image_path << std::endl;
    return 1;
  }

  const std::string win = "Interactive points segmentation";
  UiState state;
  state.base = image.clone();
  state.image_size = cv::Size(image.cols, image.rows);
  redraw(&state);

  SAM3TrackerPoints tracker(engine_path);
  cv::namedWindow(win, cv::WINDOW_AUTOSIZE);
  cv::setMouseCallback(win, on_mouse, &state);
  cv::imshow(win, state.display);

  std::cout << "Click points for object 1, Enter to segment; then click for "
               "object 2, Enter again; etc.\n";

  for (;;) {
    const int k = cv::waitKey(30) & 0xff;
    if (k == 'q' || k == 27)
      break;
    if (k == 'r') {
      state.committed_pts.clear();
      state.committed_lbl.clear();
      state.current_pts.clear();
      state.current_lbl.clear();
      state.last_labels = cv::Mat();
      redraw(&state);
      cv::imshow(win, state.display);
      continue;
    }
    if (k != 13 && k != 10)
      continue;

    if (!state.current_pts.empty()) {
      state.committed_pts.push_back(std::move(state.current_pts));
      state.committed_lbl.push_back(std::move(state.current_lbl));
      state.current_pts.clear();
      state.current_lbl.clear();
    }

    if (state.committed_pts.empty())
      continue;

    try {
      SAM3TrackerPointsInput sam3_tracker_input(
          state.committed_pts, state.committed_lbl, state.image_size);
      state.last_labels =
          tracker.interactive_segmentation(image, sam3_tracker_input);
    } catch (const std::exception &e) {
      std::cerr << e.what() << std::endl;
      state.last_labels = cv::Mat();
    }
    redraw(&state);
    cv::imshow(win, state.display);
  }

  cv::destroyAllWindows();
  return 0;
}
