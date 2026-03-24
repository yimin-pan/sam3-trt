#include "prepost.cuh"

__device__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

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
  int mask_loc_x = x * mask_width / result_width;
  mask_loc_x = min(mask_loc_x, mask_width - 1);
  int mask_loc_y = y * mask_height / result_height;
  mask_loc_y = min(mask_loc_y, mask_height - 1);
  int mask_loc = mask_loc_y * mask_width + mask_loc_x;
  float prob = sigmoidf(mask[mask_loc]);
  result[y * result_width + x] = (prob > mask_threshold)
                                     ? static_cast<uint8_t>(255)
                                     : static_cast<uint8_t>(0);
}

__global__ void postprocess_instance_segmentation(
    uint8_t *__restrict__ label_map, const float *__restrict__ mask_logits,
    const float *__restrict__ mask_score_logits,
    const float *__restrict__ batch_presence_logits, int mask_width,
    int mask_height, int batch_idx, float score_threshold,
    float mask_threshold) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= mask_width || y >= mask_height)
    return;
  const int hw = mask_width * mask_height;
  const int pixel_idx = y * mask_width + x;
  const int batch_stride = SAM3_NUM_MASKS * hw;

  uint8_t label = 0;
  for (int mask_idx = 0; mask_idx < SAM3_NUM_MASKS; ++mask_idx) {
    int score_idx = batch_idx * SAM3_NUM_MASKS + mask_idx;
    float mask_score = sigmoidf(mask_score_logits[score_idx]);
    float batch_score = sigmoidf(batch_presence_logits[batch_idx]);
    float score = mask_score * batch_score;
    if (score < score_threshold)
      continue;
    const int mask_loc = batch_idx * batch_stride + mask_idx * hw + pixel_idx;
    float prob = sigmoidf(mask_logits[mask_loc]);
    if (prob < mask_threshold)
      continue;
    label = static_cast<uint8_t>(mask_idx + 1);
    break;
  }
  label_map[pixel_idx] = label;
}

__global__ void postprocess_interactive_segmentation(
    uint8_t *__restrict__ label_map, const float *__restrict__ mask_logits,
    int mask_width, int mask_height, int batch_idx, int num_masks,
    float mask_threshold) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= mask_width || y >= mask_height)
    return;
  const int hw = mask_width * mask_height;
  const int pixel_idx = y * mask_width + x;
  const int batch_stride = num_masks * hw;

  uint8_t label = 0;
  for (int mask_idx = 0; mask_idx < num_masks; ++mask_idx) {
    const int mask_loc = batch_idx * batch_stride + mask_idx * hw + pixel_idx;
    float prob = sigmoidf(mask_logits[mask_loc]);
    if (prob < mask_threshold)
      continue;
    label = static_cast<uint8_t>(mask_idx + 1);
    break;
  }
  label_map[pixel_idx] = label;
}
