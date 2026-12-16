#include "prepost.cuh"

__device__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float bilinear_interpolate_logit(const float *mask, int mask_width,
                                            int mask_height, int x, int y,
                                            int result_width,
                                            int result_height, bool probabilities = false) {
  const float src_x =
      ((static_cast<float>(x) + 0.5f) * static_cast<float>(mask_width) /
       static_cast<float>(result_width)) -
      0.5f;
  const float src_y =
      ((static_cast<float>(y) + 0.5f) * static_cast<float>(mask_height) /
       static_cast<float>(result_height)) -
      0.5f;

  const float sx =
      fminf(fmaxf(src_x, 0.0f), static_cast<float>(mask_width - 1));
  const float sy =
      fminf(fmaxf(src_y, 0.0f), static_cast<float>(mask_height - 1));

  const int x0 = static_cast<int>(floorf(sx));
  const int y0 = static_cast<int>(floorf(sy));
  const int x1 = min(x0 + 1, mask_width - 1);
  const int y1 = min(y0 + 1, mask_height - 1);

  const float dx = sx - static_cast<float>(x0);
  const float dy = sy - static_cast<float>(y0);

  float v00 = mask[y0 * mask_width + x0];
  float v01 = mask[y0 * mask_width + x1];
  float v10 = mask[y1 * mask_width + x0];
  float v11 = mask[y1 * mask_width + x1];

  if (probabilities) {
    v00 = sigmoidf(v00);
    v01 = sigmoidf(v01);
    v10 = sigmoidf(v10);
    v11 = sigmoidf(v11);
  }
  const float top = v00 + dx * (v01 - v00);
  const float bottom = v10 + dx * (v11 - v10);
  return top + dy * (bottom - top);
}

// Separable antialiased bilinear resize with uint8 rounding after each
// direction, matching the SAM 3 processor. Each thread emits one RGB pixel.
__global__ void preprocess(uint8_t *src, float *dst, int src_width,
                           int src_height, int src_channels) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= SAM3_INPUT_WIDTH || y >= SAM3_INPUT_HEIGHT)
    return;

  const float sx = float(src_width) / SAM3_INPUT_WIDTH;
  const float sy = float(src_height) / SAM3_INPUT_HEIGHT;
  const float cx = (x + .5f) * sx - .5f;
  const float cy = (y + .5f) * sy - .5f;
  const float rx = fmaxf(1.f, sx), ry = fmaxf(1.f, sy);
  const int left = max(0, int(ceilf(cx - rx)));
  const int right = min(src_width - 1, int(floorf(cx + rx)));
  const int top = max(0, int(ceilf(cy - ry)));
  const int bottom = min(src_height - 1, int(floorf(cy + ry)));
  float color[3] = {}, total = 0;
  for (int v = top; v <= bottom; ++v) {
    const float wy = fmaxf(0.f, 1.f - fabsf(v - cy) / ry);
    float row[3] = {}, weight = 0;
    for (int u = left; u <= right; ++u) {
      const float wx = fmaxf(0.f, 1.f - fabsf(u - cx) / rx);
      const auto *pixel = src + (v * src_width + u) * src_channels;
      for (int c = 0; c < 3; ++c)
        row[c] += wx * pixel[c];
      weight += wx;
    }
    for (int c = 0; c < 3; ++c)
      color[c] += wy * floorf(row[c] / weight + .5f);
    total += wy;
  }
  for (int c = 0; c < 3; ++c) {
    const float value = floorf(color[c] / total + .5f);
    dst[(c * SAM3_INPUT_HEIGHT + y) * SAM3_INPUT_WIDTH + x] = value / 127.5f - 1.f;
  }
}

__global__ void postprocess_semantic_segmentation(
    uint8_t *__restrict__ result, const float *__restrict__ mask,
    int result_width, int result_height, int mask_width, int mask_height,
    float mask_threshold) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= result_width || y >= result_height)
    return;
  const float logit = bilinear_interpolate_logit(
      mask, mask_width, mask_height, x, y, result_width, result_height);
  float prob = sigmoidf(logit);
  result[y * result_width + x] = (prob > mask_threshold)
                                     ? static_cast<uint8_t>(255)
                                     : static_cast<uint8_t>(0);
}

__global__ void postprocess_instance_segmentation(
    uint8_t *__restrict__ label_map, const float *__restrict__ mask_logits,
    const float *__restrict__ mask_score_logits,
    const float *__restrict__ batch_presence_logits, int result_width,
    int result_height, int mask_width, int mask_height,
    float score_threshold, float mask_threshold) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= result_width || y >= result_height)
    return;
  const int hw = mask_width * mask_height;
  const int pixel_idx = y * result_width + x;
  uint8_t label = 0;
  for (int mask_idx = 0; mask_idx < SAM3_NUM_MASKS; ++mask_idx) {
    int score_idx = mask_idx;
    float mask_score = sigmoidf(mask_score_logits[score_idx]);
    float batch_score = sigmoidf(batch_presence_logits[0]);
    float score = mask_score * batch_score;
    if (score < score_threshold)
      continue;
    const float *mask = mask_logits + mask_idx * hw;
    const float logit = bilinear_interpolate_logit(
        mask, mask_width, mask_height, x, y, result_width, result_height);
    float prob = sigmoidf(logit);
    if (prob < mask_threshold)
      continue;
    label = static_cast<uint8_t>(mask_idx + 1);
    break;
  }
  label_map[pixel_idx] = label;
}

__global__ void postprocess_interactive_segmentation(
    uint8_t *__restrict__ label_map, const float *__restrict__ pred_masks,
    const float *__restrict__ iou_scores, int result_width, int result_height,
    int mask_width, int mask_height, int num_objects, int num_masks,
    float mask_threshold) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= result_width || y >= result_height)
    return;
  const int hw = mask_width * mask_height;
  const int pixel_idx = y * result_width + x;
  const int per_object_mask_stride = num_masks * hw;
  uint8_t label = 0;
  for (int obj_idx = 0; obj_idx < num_objects; ++obj_idx) {
    const float *obj_iou = iou_scores + obj_idx * num_masks;
    int best_mask_idx = 0;
    float best_iou = obj_iou[0];
    for (int m = 1; m < num_masks; ++m) {
      if (obj_iou[m] > best_iou) {
        best_iou = obj_iou[m];
        best_mask_idx = m;
      }
    }

    const float *mask =
        pred_masks + obj_idx * per_object_mask_stride + best_mask_idx * hw;
    const float logit = bilinear_interpolate_logit(
        mask, mask_width, mask_height, x, y, result_width, result_height);
    float prob = sigmoidf(logit);
    if (prob < mask_threshold)
      continue;
    label = static_cast<uint8_t>(obj_idx + 1);
    break;
  }
  label_map[pixel_idx] = label;
}

// Both scored APIs resize probabilities, then binarize with a strict threshold.
__device__ bool foreground(const float *logits, int x, int y, int width,
                           int height, float threshold) {
  return bilinear_interpolate_logit(logits, SAM3_OUTMASK_WIDTH, SAM3_OUTMASK_HEIGHT,
                                    x, y, width, height, true) > threshold;
}

__global__ void postprocess_union(uint8_t *mask, const float *logits,
                                  SAM3Queries queries, int width, int height,
                                  float threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;
  for (int i = 0; i < queries.count; ++i) {
    const auto *query =
        logits + queries.ids[i] * SAM3_OUTMASK_WIDTH * SAM3_OUTMASK_HEIGHT;
    if (foreground(query, x, y, width, height, threshold)) {
      mask[y * width + x] = 255;
      return;
    }
  }
  mask[y * width + x] = 0;
}

// One warp per row tile. Only the first lane updates the bounding rectangle.
__global__ void postprocess_crop(uint8_t *mask, int *bounds, const float *logits,
                                 int width, int height, float threshold) {
  const int left = blockIdx.x * 32;
  const int x = left + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (y >= height)
    return;
  bool on = false;
  if (x < width) {
    on = foreground(logits, x, y, width, height, threshold);
    mask[y * width + x] = on ? 255 : 0;
  }
  const unsigned bits = __ballot_sync(0xffffffff, on);
  if (threadIdx.x == 0 && bits) {
    atomicMin(bounds, left + __ffs(bits) - 1);
    atomicMin(bounds + 1, y);
    atomicMax(bounds + 2, left + 31 - __clz(bits));
    atomicMax(bounds + 3, y);
  }
}
