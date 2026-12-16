#pragma once
#include <stdint.h>
#include <stdio.h>
#include <vector>

#include <cuda_runtime.h>

#define SAM3_PIXEL_NORMALIZATION 0.00392156862745098
#define SAM3_IMG_MEAN 0.5
#define SAM3_IMG_STD 0.5
#define SAM3_NUM_MASKS 200
#define SAM3_INPUT_CHANNELS 3
#define SAM3_INPUT_WIDTH 1008
#define SAM3_INPUT_HEIGHT 1008
#define SAM3_OUTMASK_WIDTH 288
#define SAM3_OUTMASK_HEIGHT 288
#define SAM3_TRACKER_NUM_MASK 3
#define SAM3_TRACKER_MAX_OBJECTS 32
#define SAM3_TRACKER_MAX_POINTS 32
#define SAM3_REFINE_MAX_POINTS 128

__device__ float sigmoidf(float x);

__global__ void preprocess(uint8_t *src, float *dst, int src_width,
                           int src_height, int src_channels);

/** Binary semantic mask: result is single-channel (0 or 255) at result_width x
 * result_height. */
__global__ void postprocess_semantic_segmentation(
    uint8_t *__restrict__ result, const float *__restrict__ mask,
    int result_width, int result_height, int mask_width, int mask_height,
    float mask_threshold);

/** Per-pixel loop over Q masks (lowest qualifying mask index wins). Labels
 * 0..SAM3_NUM_MASKS. */
__global__ void postprocess_instance_segmentation(
    uint8_t *__restrict__ label_map, const float *__restrict__ mask_logits,
    const float *__restrict__ mask_score_logits,
    const float *__restrict__ batch_presence_logits, int result_width,
    int result_height, int mask_width, int mask_height,
    float score_threshold, float mask_threshold);

/** Tracker / interactive: pred_masks (B, n_obj, n_mask, H, W). For each object,
 * choose argmax over iou_scores mask channel, then apply threshold. */
__global__ void postprocess_interactive_segmentation(
    uint8_t *__restrict__ label_map, const float *__restrict__ pred_masks,
    const float *__restrict__ iou_scores, int result_width, int result_height,
    int mask_width, int mask_height, int num_objects, int num_masks,
    float mask_threshold);

// One independent binary mask and its inclusive foreground bounds.
__global__ void postprocess_crop(uint8_t *mask, int *bounds, const float *logits,
                                 int width, int height, float threshold);

// Pass the accepted query IDs as a kernel argument, without a device allocation.
struct SAM3Queries {
  int count;
  int ids[SAM3_NUM_MASKS];
};

__global__ void postprocess_union(uint8_t *mask, const float *logits,
                                  SAM3Queries queries, int width, int height,
                                  float threshold);
