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

void draw_help(cv::Mat &img) {
  const char *lines[] = {
      "Drag left mouse: draw / redraw current box",
      "Enter: confirm current box and run inference",
      "R: reset all boxes and mask",
      "Q / Esc: quit",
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

struct UiState {
  cv::Mat base;
  cv::Mat display;
  cv::Size image_size;
  std::vector<cv::Rect> committed_boxes;
  cv::Rect current_box;
  bool has_current_box{false};
  bool dragging{false};
  cv::Point drag_start;
  cv::Mat last_labels;
};

cv::Rect normalize_rect(const cv::Point &a, const cv::Point &b) {
  const int x1 = std::min(a.x, b.x);
  const int y1 = std::min(a.y, b.y);
  const int x2 = std::max(a.x, b.x);
  const int y2 = std::max(a.y, b.y);
  return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

void redraw(UiState *s) {
  s->display = s->base.clone();
  if (!s->last_labels.empty()) {
    draw_mask_overlay(s->display, s->last_labels, 0.45f);
  }
  for (const auto &r : s->committed_boxes) {
    cv::rectangle(s->display, r, {0, 255, 0}, 2, cv::LINE_AA);
  }
  if (s->has_current_box && s->current_box.width > 0 && s->current_box.height > 0) {
    cv::rectangle(s->display, s->current_box, {0, 255, 255}, 2, cv::LINE_AA);
  }
  draw_help(s->display);
}

void on_mouse(int event, int x, int y, int, void *userdata) {
  auto *s = static_cast<UiState *>(userdata);
  const int clamped_x = std::max(0, std::min(x, s->image_size.width - 1));
  const int clamped_y = std::max(0, std::min(y, s->image_size.height - 1));
  const cv::Point p(clamped_x, clamped_y);

  if (event == cv::EVENT_LBUTTONDOWN) {
    s->dragging = true;
    s->drag_start = p;
    s->current_box = cv::Rect(p.x, p.y, 0, 0);
    s->has_current_box = false;
    redraw(s);
    cv::imshow("Interactive box segmentation", s->display);
    return;
  }
  if (event == cv::EVENT_MOUSEMOVE && s->dragging) {
    s->current_box = normalize_rect(s->drag_start, p);
    s->has_current_box = (s->current_box.width > 0 && s->current_box.height > 0);
    redraw(s);
    cv::imshow("Interactive box segmentation", s->display);
    return;
  }
  if (event == cv::EVENT_LBUTTONUP && s->dragging) {
    s->dragging = false;
    s->current_box = normalize_rect(s->drag_start, p);
    s->has_current_box = (s->current_box.width > 0 && s->current_box.height > 0);
    redraw(s);
    cv::imshow("Interactive box segmentation", s->display);
  }
}

} // namespace

int main(int argc, char **argv) {
  const std::string image_path =
      (argc >= 2) ? std::string(argv[1]) : DEFAULT_IMAGE_PATH;
  const std::string engine_path =
      (argc >= 3) ? std::string(argv[2]) : SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH;

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Failed to load: " << image_path << std::endl;
    return 1;
  }

  const std::string win = "Interactive box segmentation";
  UiState state;
  state.base = image.clone();
  state.image_size = cv::Size(image.cols, image.rows);
  redraw(&state);

  std::cout << "Drag to draw/redraw box. Press Enter to confirm and segment.\n";

  SAM3TrackerBox tracker(engine_path);
  cv::namedWindow(win, cv::WINDOW_AUTOSIZE);
  cv::setMouseCallback(win, on_mouse, &state);

  for (;;) {
    redraw(&state);
    cv::imshow(win, state.display);

    const int k = cv::waitKey(30) & 0xff;
    if (k == 'q' || k == 27)
      break;
    if (k == 'r') {
      state.committed_boxes.clear();
      state.current_box = cv::Rect();
      state.has_current_box = false;
      state.dragging = false;
      state.last_labels = cv::Mat();
      continue;
    }
    if (k != 13 && k != 10)
      continue;
    if (!state.has_current_box)
      continue;

    state.committed_boxes.push_back(state.current_box);
    state.has_current_box = false;
    try {
      SAM3TrackerBoxInput sam3_tracker_input(state.committed_boxes,
                                             state.image_size);
      state.last_labels = tracker.interactive_segmentation(image, sam3_tracker_input);
    } catch (const std::exception &e) {
      std::cerr << e.what() << std::endl;
      state.committed_boxes.pop_back();
      state.last_labels = cv::Mat();
    }
  }

  cv::destroyAllWindows();
  return 0;
}
