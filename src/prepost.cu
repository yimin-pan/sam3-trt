#include "prepost.cuh"

__device__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float bilinear_interpolate_logit(const float *mask, int mask_width,
                                            int mask_height, int x, int y,
                                            int result_width,
                                            int result_height) {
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

  const float v00 = mask[y0 * mask_width + x0];
  const float v01 = mask[y0 * mask_width + x1];
  const float v10 = mask[y1 * mask_width + x0];
  const float v11 = mask[y1 * mask_width + x1];

  const float top = v00 + dx * (v01 - v00);
  const float bottom = v10 + dx * (v11 - v10);
  return top + dy * (bottom - top);
}

__global__ void preprocess(uint8_t *src, float *dst, int src_width,
                           int src_height, int src_channels) {
  int dstX = blockIdx.x * blockDim.x + threadIdx.x;
  int dstY = blockIdx.y * blockDim.y + threadIdx.y;

  int dst_min_x = dstX * THREAD_COARSENING_FACTOR;
  int dst_min_y = dstY * THREAD_COARSENING_FACTOR;

  if (dst_min_x < SAM3_INPUT_WIDTH && dst_min_y < SAM3_INPUT_HEIGHT) {
    int dst_channel_stride = SAM3_INPUT_WIDTH * SAM3_INPUT_HEIGHT;

#pragma unroll
    for (int ix = 0; ix < THREAD_COARSENING_FACTOR; ix++) {
#pragma unroll
      for (int iy = 0; iy < THREAD_COARSENING_FACTOR; iy++) {
        int dst_loc_x = dstX * THREAD_COARSENING_FACTOR + ix;
        int dst_loc_y = dstY * THREAD_COARSENING_FACTOR + iy;

        if (dst_loc_x >= SAM3_INPUT_WIDTH || dst_loc_y >= SAM3_INPUT_HEIGHT)
          continue;

        int src_loc_x = src_width * dst_loc_x / SAM3_INPUT_WIDTH;
        src_loc_x = min(src_loc_x, src_width - 1);
        int src_loc_y = src_height * dst_loc_y / SAM3_INPUT_HEIGHT;
        src_loc_y = min(src_loc_y, src_height - 1);

        int dst_loc = dst_loc_y * SAM3_INPUT_WIDTH + dst_loc_x;
        int src_loc = (src_loc_y * src_width + src_loc_x) * src_channels;

        float dr =
            (static_cast<float>(src[src_loc]) * SAM3_PIXEL_NORMALIZATION -
             SAM3_IMG_MEAN) /
            SAM3_IMG_STD;
        float dg =
            (static_cast<float>(src[src_loc + 1]) * SAM3_PIXEL_NORMALIZATION -
             SAM3_IMG_MEAN) /
            SAM3_IMG_STD;
        float db =
            (static_cast<float>(src[src_loc + 2]) * SAM3_PIXEL_NORMALIZATION -
             SAM3_IMG_MEAN) /
            SAM3_IMG_STD;

        dst[dst_loc] = dr;
        dst[dst_loc + dst_channel_stride] = dg;
        dst[dst_loc + 2 * dst_channel_stride] = db;
      }
    }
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
