"""Export SAM 3 models, build TensorRT plans and run the PCS detector."""

from pathlib import Path

MODEL_DIRS = {
    "encoder": Path("exports/sam3_encoder"),
    "decoder": Path("exports/sam3_decoder"),
    "refine": Path("exports/sam3_refine"),
    "pcs": Path("exports/sam3_pcs"),
    "box": Path("exports/sam3_tracker_box"),
    "points": Path("exports/sam3_tracker_points"),
}
