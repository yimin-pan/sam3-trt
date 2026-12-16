"""Shared helpers for loading SAM3 sub-models from the combined video checkpoint."""

import torch
from transformers import Sam3TrackerModel, Sam3TrackerProcessor, Sam3VideoModel
from transformers.models.sam3 import Sam3Model, Sam3Processor
from transformers.models.sam3_tracker.modeling_sam3_tracker import Sam3TrackerMaskDecoder


_REPO_ID = "facebook/sam3"


def _load_video_model():
    return Sam3VideoModel.from_pretrained(_REPO_ID)


def load_detector():
    """Load Sam3Model (PCS detector) with correct weights from the video checkpoint."""
    video_model = _load_video_model()
    video_sd = video_model.state_dict()

    det_sd = {k[len("detector_model."):]: v for k, v in video_sd.items() if k.startswith("detector_model.")}
    config = video_model.config.detector_config
    config._attn_implementation = "eager"
    det_model = Sam3Model(config)
    det_model.load_state_dict(det_sd, strict=False)
    return det_model


def load_detector_processor():
    return Sam3Processor.from_pretrained(_REPO_ID)


class _RefinementDecoder(Sam3TrackerMaskDecoder):
    def _get_stability_scores(self, mask_logits):
        # A 288×288 count can overflow FP16. Averaging rows first scales both
        # areas by the same factor and bounds each reduction by 288.
        delta = self.dynamic_multimask_stability_delta
        inner = (mask_logits > delta).float().mean(-1).sum(-1)
        outer = (mask_logits > -delta).float().mean(-1).sum(-1)
        return torch.where(outer > 0, inner / outer, 1.0)


def load_tracker(*, refine=False):
    """The tracker shares the detector's backbone and has its own feature pyramid."""
    video_model = _load_video_model()
    video_sd = video_model.state_dict()
    tracker_model = Sam3TrackerModel(video_model.config.tracker_config)
    if refine:
        tracker_model.mask_decoder = _RefinementDecoder(tracker_model.mask_decoder.config)

    def source_key(name):
        if name.startswith("vision_encoder.backbone."):
            return "detector_model." + name
        if name.startswith("vision_encoder.neck."):
            return "tracker_neck." + name.removeprefix("vision_encoder.neck.")
        return "tracker_model." + name

    # Skip video-only memory layers while requiring every image tracker weight.
    tracker_model.load_state_dict({k: video_sd[source_key(k)] for k in tracker_model.state_dict()})
    return tracker_model


def load_tracker_processor():
    return Sam3TrackerProcessor.from_pretrained(_REPO_ID)
