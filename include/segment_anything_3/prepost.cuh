#pragma once
#include <stdint.h>
#include <stdio.h>
#include <vector>

#include <cuda_runtime.h>

#define THREAD_COARSENING_FACTOR 2
#define SAM3_RESCALE_FACTOR 0.00392156862745098
#define SAM3_IMG_MEAN 0.5
#define SAM3_IMG_STD 0.5
#define SAM3_NUM_MASKS 200
#define SAM3_INPUT_CHANNELS 3
#define SAM3_OUTMASK_WIDTH 288
#define SAM3_OUTMASK_HEIGHT 288
#define SAM3_MASK_ALPHA 0.3

__device__ float sigmoidf(float x);

__global__ void preprocess(uint8_t *src, float *dst, int src_width,
                                 int src_height, int src_channels,
                                 int dst_width, int dst_height);

/** Binary semantic mask: result is single-channel (0 or 255) at result_width x result_height. */
__global__ void postprocess_semantic_segmentation(uint8_t *__restrict__ result,
                                       const float *__restrict__ mask,
                                       int result_width, int result_height,
                                       int mask_width, int mask_height,
                                       float mask_threshold);

__global__ void
postprocess_instance_segmentation(uint32_t *__restrict__ label_map,
                 const float *__restrict__ mask_logits,
                 const float *__restrict__ mask_score_logits,
                 const float *__restrict__ batch_presence_logits,
                 int mask_width, int mask_height, int batch_idx,
                 float score_threshold, float mask_threshold);
