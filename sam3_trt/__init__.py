"""SAM 3 TensorRT inference, export and plan building."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .native import Detector, Tracker

__all__ = ["Detector", "Tracker", "MODEL_DIRS"]

MODEL_DIRS = {
    "encoder": Path("exports/sam3_encoder"),
    "decoder": Path("exports/sam3_decoder"),
    "refine": Path("exports/sam3_refine"),
    "pcs": Path("exports/sam3_pcs"),
    "box": Path("exports/sam3_tracker_box"),
    "points": Path("exports/sam3_tracker_points"),
}


def __getattr__(name):
    # Keep export and plan building independent of the native deployment stack.
    if name in ("Detector", "Tracker"):
        from . import native

        return getattr(native, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
