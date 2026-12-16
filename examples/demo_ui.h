#pragma once

#include "sam3_image.h"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace demo {

enum class Mode { Instances = 1, Semantic, Boxes, Points };

struct Prompts {
  Mode mode;
  std::string text;
  std::vector<SAM3Rect> boxes{};
  std::vector<std::vector<SAM3Point>> points{};
  std::vector<std::vector<int64_t>> labels{};
};

// Mouse coordinates and annotations use preview pixels. The tracker input
// constructors scale them to model coordinates using the same preview size.
class Viewer {
public:
  using Predict = std::function<SAM3Mask(const Prompts &)>;

  Viewer(cv::Mat preview, Predict predict, Mode mode, std::string text)
      : image_(std::move(preview)), predict_(std::move(predict)),
        input_{mode, std::move(text)} {
    infer(input_);
  }

  bool key(int k) {
    if (k < 0)
      return true;
    dirty_ = true;
    const bool enter = k == 13 || k == 10;
    if (editing_) {
      if (k == 27) {
        editing_.reset();
      } else if (enter && !editing_->empty()) {
        infer({input_.mode, *editing_});
        editing_.reset();
      } else if ((k == 8 || k == 127) && !editing_->empty()) {
        editing_->pop_back();
      } else if (k >= 32 && k <= 126) {
        editing_->push_back(static_cast<char>(k));
      }
      return true;
    }
    if (k == 27 || k == 'q' || k == 'Q')
      return false;
    if (k >= '1' && k <= '4') {
      const auto mode = static_cast<Mode>(k - '0');
      if (mode != input_.mode)
        infer({mode, input_.text});
    } else if (k == 'r' || k == 'R') {
      reset();
    } else if (text_mode()) {
      if (k == 't' || k == 'T')
        editing_.emplace();
      else if (enter)
        infer(input_);
    } else if (enter && input_.mode == Mode::Boxes && !drag_ && !box_.empty()) {
      auto next = input_;
      next.boxes.push_back({box_.x, box_.y, box_.width, box_.height});
      if (infer(std::move(next)))
        box_ = {};
    } else if (enter && input_.mode == Mode::Points) {
      next_object_ = true;
    }
    return true;
  }

  void mouse(int event, int x, int y, int flags) {
    if (editing_ || text_mode())
      return;
    cv::Point p(x, y);
    if (!drag_ && !cv::Rect({}, image_.size()).contains(p))
      return;
    if (input_.mode == Mode::Boxes) {
      if (event == cv::EVENT_LBUTTONDOWN) {
        drag_ = p;
        box_ = {};
      } else if (drag_ && (event == cv::EVENT_MOUSEMOVE || event == cv::EVENT_LBUTTONUP)) {
        p.x = std::clamp(x, 0, image_.cols);
        p.y = std::clamp(y, 0, image_.rows);
        box_ = cv::Rect(*drag_, p);
        if (event == cv::EVENT_LBUTTONUP)
          drag_.reset();
      } else {
        return;
      }
    } else if (event == cv::EVENT_LBUTTONDOWN) {
      auto next = input_;
      if (next_object_) {
        next.points.emplace_back();
        next.labels.emplace_back();
      }
      next.points.back().push_back({float(x), float(y)});
      next.labels.back().push_back((flags & cv::EVENT_FLAG_SHIFTKEY) ? 0 : 1);
      if (infer(std::move(next)))
        next_object_ = false;
    } else {
      return;
    }
    dirty_ = true;
  }

  void run() {
    constexpr auto window = "SAM 3";
    cv::namedWindow(window, cv::WINDOW_AUTOSIZE | cv::WINDOW_GUI_NORMAL);
    cv::setMouseCallback(window, [](int e, int x, int y, int flags, void *data) {
      static_cast<Viewer *>(data)->mouse(e, x, y, flags);
    }, this);
    do {
      if (dirty_) {
        cv::imshow(window, render());
        dirty_ = false;
      }
    } while (key(cv::waitKey(25)) && cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) >= 1);
    cv::destroyAllWindows();
  }

  cv::Mat render() const {
    cv::Mat frame;
    cv::copyMakeBorder(overlay_.empty() ? image_ : overlay_, frame, 0, 82, 0,
                       std::max(0, 600 - image_.cols), cv::BORDER_CONSTANT, {29, 26, 24});
    for (const auto &box : input_.boxes)
      cv::rectangle(frame, cv::Rect(box.x, box.y, box.width, box.height),
                    {90, 235, 130}, 2);
    if (!box_.empty())
      cv::rectangle(frame, box_, {0, 210, 255}, 2);
    for (size_t i = 0; i < input_.points.size(); ++i) {
      for (size_t j = 0; j < input_.points[i].size(); ++j) {
        const auto &click = input_.points[i][j];
        const cv::Point p(cvRound(click.x), cvRound(click.y));
        cv::circle(frame, p, 6, {0, 0, 0}, -1, cv::LINE_AA);
        if (input_.labels[i][j])
          cv::circle(frame, p, 4, color(i), -1, cv::LINE_AA);
        else
          cv::line(frame, p - cv::Point(4, 0), p + cv::Point(4, 0), {80, 150, 255}, 2);
      }
    }
    const cv::Scalar accent(195, 230, 90), white(240, 240, 240);
    auto label = [&](const std::string &s, int x, int y, cv::Scalar ink) {
      cv::putText(frame, s, {x, image_.rows + y}, cv::FONT_HERSHEY_SIMPLEX,
                  0.48, ink, 1, cv::LINE_AA);
    };
    const char *tabs[] = {"1  Instances", "2  Semantic", "3  Boxes", "4  Points"};
    for (int i = 0; i < 4; ++i) {
      const bool selected = i + 1 == static_cast<int>(input_.mode);
      label(tabs[i], 14 + i * 125, 21, selected ? accent : white);
    }
    label("Q  Quit", 516, 21, white);
    if (editing_) {
      const auto line = "Prompt  " + *editing_ + "_";
      const int width = cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, nullptr).width;
      label(line, std::min(14, frame.cols - width - 14), 46, accent);
      label("Enter to apply    Esc to cancel", 14, 68, white);
    } else {
      label(hint(), 14, 46, white);
      if (!error_.empty())
        label(error_, 14, 68, {90, 150, 255});
      else if (text_mode())
        label(input_.text, 14, 68, accent);
      else
        label(input_.mode == Mode::Boxes ? "Enter to add box    R to reset"
                                         : "Enter for next object    R to reset", 14, 68, accent);
    }
    return frame;
  }

private:
  bool text_mode() const {
    return input_.mode == Mode::Instances || input_.mode == Mode::Semantic;
  }

  const char *hint() const {
    if (text_mode())
      return "T to type a prompt    Enter to run    R to clear";
    if (input_.mode == Mode::Boxes)
      return "Drag to draw or replace a box";
    return next_object_ ? "Start object    Click positive    Shift-click negative"
                        : "Refine object    Click positive    Shift-click negative";
  }

  static cv::Vec3b color(size_t i) {
    static const cv::Vec3b colors[] = {{118, 185, 0}, {0, 159, 230}, {233, 180, 86},
                                       {66, 228, 240}, {178, 114, 0}, {115, 85, 240}};
    return colors[i % std::size(colors)];
  }

  void reset() {
    input_ = {input_.mode, input_.text};
    drag_.reset();
    box_ = {};
    next_object_ = true;
    overlay_.release();
    error_.clear();
  }

  // Commit the new prompts only after the requested mode succeeds.
  bool infer(Prompts next) {
    try {
      auto mask = predict_(next);
      if (next.mode != input_.mode)
        reset();
      input_ = std::move(next);
      error_.clear();
      if (mask.empty())
        return true;
      cv::Mat_<uint8_t> labels(mask.height, mask.width, mask.pixels.data());
      if (input_.mode == Mode::Instances) {
        std::bitset<256> ids;
        for (auto id : labels)
          ids.set(id);
        std::cout << "Visible instances for " << input_.text << " = " << ids.reset(0).count() << '\n';
      }
      cv::resize(labels, labels, image_.size(), 0, 0, cv::INTER_NEAREST);
      overlay_ = image_.clone();
      for (int y = 0; y < labels.rows; ++y) {
        auto *row = overlay_.ptr<cv::Vec3b>(y);
        const auto *ids = labels.ptr<uint8_t>(y);
        for (int x = 0; x < labels.cols; ++x)
          if (ids[x])
            row[x] = input_.mode == Mode::Semantic ? cv::Vec3b(0, 255, 0) : color(ids[x] - 1);
      }
      cv::addWeighted(overlay_, 0.45, image_, 0.55, 0, overlay_);
      return true;
    } catch (const std::exception &e) {
      error_ = e.what();
      std::cerr << error_ << '\n';
      return false;
    }
  }

  cv::Mat image_, overlay_;
  Predict predict_;
  Prompts input_;
  std::optional<cv::Point> drag_;
  cv::Rect box_;
  std::optional<std::string> editing_;
  std::string error_;
  bool next_object_ = true, dirty_ = true;
};

} // namespace demo
