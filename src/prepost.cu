#include "segment_anything_3/prepost.cuh"

__device__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void pre_process_sam3(uint8_t *src, float *dst, int src_width,
                                 int src_height, int src_channels,
                                 int dst_width, int dst_height) {
  int dstX = blockIdx.x * blockDim.x + threadIdx.x;
  int dstY = blockIdx.y * blockDim.y + threadIdx.y;

  int dst_min_x = dstX * THREAD_COARSENING_FACTOR;
  int dst_min_y = dstY * THREAD_COARSENING_FACTOR;

  if (dst_min_x < dst_width && dst_min_y < dst_height) {
    int dst_channel_stride = dst_width * dst_height;

#pragma unroll
    for (int ix = 0; ix < THREAD_COARSENING_FACTOR; ix++) {
#pragma unroll
      for (int iy = 0; iy < THREAD_COARSENING_FACTOR; iy++) {
        int dst_loc_x = dstX * THREAD_COARSENING_FACTOR + ix;
        int dst_loc_y = dstY * THREAD_COARSENING_FACTOR + iy;

        if (dst_loc_x >= dst_width || dst_loc_y >= dst_height)
          continue;

        int src_loc_x = src_width * dst_loc_x / dst_width;
        src_loc_x = min(src_loc_x, src_width - 1);
        int src_loc_y = src_height * dst_loc_y / dst_height;
        src_loc_y = min(src_loc_y, src_height - 1);

        int dst_loc = dst_loc_y * dst_width + dst_loc_x;
        int src_loc = (src_loc_y * src_width + src_loc_x) * src_channels;

        float dr = (static_cast<float>(src[src_loc]) * SAM3_RESCALE_FACTOR - SAM3_IMG_MEAN) / SAM3_IMG_STD;
        float dg = (static_cast<float>(src[src_loc + 1]) * SAM3_RESCALE_FACTOR - SAM3_IMG_MEAN) / SAM3_IMG_STD;
        float db = (static_cast<float>(src[src_loc + 2]) * SAM3_RESCALE_FACTOR - SAM3_IMG_MEAN) / SAM3_IMG_STD;

        dst[dst_loc] = dr;
        dst[dst_loc + dst_channel_stride] = dg;
        dst[dst_loc + 2 * dst_channel_stride] = db;
      }
    }
  }
}

__global__ void draw_semantic_seg_mask(uint8_t *src, float *mask,
                                       uint8_t *result, int src_width,
                                       int src_height, int src_channels,
                                       int mask_width, int mask_height,
                                       float mask_threshold, float3 color) {
  int resX = blockIdx.x * blockDim.x + threadIdx.x;
  int resY = blockIdx.y * blockDim.y + threadIdx.y;
  int res_min_x = resX * THREAD_COARSENING_FACTOR;
  int res_min_y = resY * THREAD_COARSENING_FACTOR;

  if (res_min_x < src_width && res_min_y < src_height) {
#pragma unroll
    for (int ix = 0; ix < THREAD_COARSENING_FACTOR; ix++) {
#pragma unroll
      for (int iy = 0; iy < THREAD_COARSENING_FACTOR; iy++) {
        int res_loc_x = resX * THREAD_COARSENING_FACTOR + ix;
        res_loc_x = min(res_loc_x, src_width - 1);
        int res_loc_y = resY * THREAD_COARSENING_FACTOR + iy;
        res_loc_y = min(res_loc_y, src_height - 1);
        int res_loc = (res_loc_y * src_width + res_loc_x) * src_channels;

        int mask_loc_x = res_loc_x * mask_width / src_width;
        int mask_loc_y = res_loc_y * mask_height / src_height;
        int mask_loc = mask_loc_y * mask_width + mask_loc_x;

        float prob = sigmoidf(mask[mask_loc]);
        prob *= (prob > mask_threshold);
        float effective_alpha = SAM3_MASK_ALPHA * prob;

        result[res_loc] = fmaxf(0, fminf(255, (1.0f - effective_alpha) * static_cast<float>(src[res_loc]) + effective_alpha * color.x));
        result[res_loc + 1] = fmaxf(0, fminf(255, (1.0f - effective_alpha) * static_cast<float>(src[res_loc + 1]) + effective_alpha * color.y));
        result[res_loc + 2] = fmaxf(0, fminf(255, (1.0f - effective_alpha) * static_cast<float>(src[res_loc + 2]) + effective_alpha * color.z));
      }
    }
  }
}

__global__ void
draw_instance_seg_mask(uint8_t *src, float *mask, float *mask_score_logits,
                       float *batch_presence_logits, uint8_t *result,
                       int src_width, int src_height, int src_channels,
                       int mask_width, int mask_height, int batch_idx,
                       int mask_start_idx, float score_threshold,
                       float mask_threshold, float3 *color_palette) {
  int mask_idx = mask_start_idx + threadIdx.z;
  if (mask_idx >= SAM3_NUM_MASKS)
    return;
  float mask_score = sigmoidf(mask_score_logits[batch_idx * SAM3_NUM_MASKS + mask_idx]);
  float batch_score = sigmoidf(batch_presence_logits[batch_idx]);
  float score = mask_score * batch_score;
  if (score < score_threshold)
    return;

  int mask_hw = mask_width * mask_height;
  float3 color = color_palette[mask_idx % SAM3_NUM_COLORS];

  int resX = blockIdx.x * blockDim.x + threadIdx.x;
  int resY = blockIdx.y * blockDim.y + threadIdx.y;
  int res_min_x = resX * THREAD_COARSENING_FACTOR;
  int res_min_y = resY * THREAD_COARSENING_FACTOR;
  if (res_min_x < src_width && res_min_y < src_height) {
#pragma unroll
    for (int ix = 0; ix < THREAD_COARSENING_FACTOR; ix++) {
#pragma unroll
      for (int iy = 0; iy < THREAD_COARSENING_FACTOR; iy++) {
        int res_loc_x = resX * THREAD_COARSENING_FACTOR + ix;
        res_loc_x = min(res_loc_x, src_width - 1);
        int res_loc_y = resY * THREAD_COARSENING_FACTOR + iy;
        res_loc_y = min(res_loc_y, src_height - 1);
        int res_loc = (res_loc_y * src_width + res_loc_x) * src_channels;

        int mask_loc_x = res_loc_x * mask_width / src_width;
        int mask_loc_y = res_loc_y * mask_height / src_height;
        int mask_loc = batch_idx * (SAM3_NUM_MASKS * mask_hw) + mask_idx * mask_hw + mask_loc_y * mask_width + mask_loc_x;

        float prob = sigmoidf(mask[mask_loc]);
        prob *= (prob > mask_threshold);
        float effective_alpha = SAM3_MASK_ALPHA * prob;
        if (effective_alpha) {
          result[res_loc] = fmaxf(0, fminf(255, (1.0f - effective_alpha) * static_cast<float>(src[res_loc]) + effective_alpha * color.x));
          result[res_loc + 1] = fmaxf(0, fminf(255, (1.0f - effective_alpha) * static_cast<float>(src[res_loc + 1]) + effective_alpha * color.y));
          result[res_loc + 2] = fmaxf(0, fminf(255, (1.0f - effective_alpha) * static_cast<float>(src[res_loc + 2]) + effective_alpha * color.z));
        }
      }
    }
  }
}

__global__ void
get_binary_masks(uint8_t *__restrict__ binary_masks,
                 uint32_t *__restrict__ counter,
                 const float *__restrict__ mask_logits,
                 const float *__restrict__ mask_score_logits,
                 const float *__restrict__ batch_presence_logits,
                 int mask_width, int mask_height, int batch_idx,
                 float score_threshold, float mask_threshold) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int mask_idx = blockIdx.z;

  if (x >= mask_width || y >= mask_height || mask_idx >= SAM3_NUM_MASKS)
    return;
  const int hw = mask_width * mask_height;

  int score_idx = batch_idx * SAM3_NUM_MASKS + mask_idx;
  float mask_score = sigmoidf(mask_score_logits[score_idx]);
  float batch_score = sigmoidf(batch_presence_logits[batch_idx]);
  float score = mask_score * batch_score;
  if (score < score_threshold)
    return;

  const int batch_stride = SAM3_NUM_MASKS * hw;
  const int mask_loc = batch_idx * batch_stride + mask_idx * hw + y * mask_width + x;
  float prob = sigmoidf(mask_logits[mask_loc]);
  if (prob < mask_threshold)
    return;

  const int binary_mask_loc = mask_idx * hw + y * mask_width + x;
  binary_masks[binary_mask_loc] = 255;
  atomicAdd(&counter[batch_idx * SAM3_NUM_MASKS + mask_idx], 1);
}
