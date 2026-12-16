"""SAM 3 TensorRT inference, export and plan building."""

from pathlib import Path

from .api import Detector, Tracker

__all__ = ["Detector", "Tracker", "MODEL_DIRS"]

MODEL_DIRS = {
    "encoder": Path("exports/sam3_encoder"),
    "decoder": Path("exports/sam3_decoder"),
    "refine": Path("exports/sam3_refine"),
    "pcs": Path("exports/sam3_pcs"),
    "box": Path("exports/sam3_tracker_box"),
    "points": Path("exports/sam3_tracker_points"),
}
