"""Shared helpers for loading SAM3 sub-models from the combined video checkpoint."""

from transformers import Sam3VideoModel
from transformers.models.sam3 import Sam3Model, Sam3Processor
from transformers import Sam3TrackerModel, Sam3TrackerProcessor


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


def load_tracker():
    """Load Sam3TrackerModel with correct weights from the video checkpoint.

    The checkpoint stores tracker weights under ``tracker_model.*`` and the
    shared vision encoder under ``detector_model.vision_encoder.*``.
    """
    video_model = _load_video_model()
    video_sd = video_model.state_dict()

    tracker_sd = {}
    for k, v in video_sd.items():
        if k.startswith("tracker_model."):
            tracker_sd[k[len("tracker_model."):]] = v
        elif k.startswith("detector_model.vision_encoder."):
            tracker_sd[k[len("detector_model."):]] = v

    tracker_model = Sam3TrackerModel(video_model.config.tracker_config)
    tracker_model.load_state_dict(tracker_sd, strict=False)
    return tracker_model


def load_tracker_processor():
    return Sam3TrackerProcessor.from_pretrained(_REPO_ID)
