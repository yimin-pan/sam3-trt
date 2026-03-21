#ifndef SEGMENT_ANYTHING_3_UTILS_H
#define SEGMENT_ANYTHING_3_UTILS_H

#include <iostream>

namespace segment_anything_3 {

inline void print_usage(const char *prog) {
  std::cerr << "Usage: " << prog
            << " [image_path] [sam3_trt_path] [prompt_txt_path]\n"
            << "  image_path       Path to input image (optional).\n"
            << "                   Default: " << DEFAULT_IMAGE_PATH << "\n"
            << "  sam3_trt_path    Path to SAM3 TensorRT plan file (optional).\n"
            << "                   Default: " << SAM3_DEFAULT_PLAN_PATH << "\n"
            << "  prompt_txt_path  Path to prompt .txt (input_ids + attention_mask lines).\n"
            << "                   Default: " << SAM3_DEFAULT_PROMPT_PATH << "\n";
}

} // namespace segment_anything_3

#endif
