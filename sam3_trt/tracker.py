"""SAM 3 box and point prompts in image or preview coordinates."""

import torch

from .runtime import Engine, _label_map


def _prompts(mode, objects, size):
    if not 1 <= len(objects) <= 32:
        raise ValueError("Expected 1 to 32 objects")
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Prompt width and height must be positive")
    scale = torch.tensor([1008 / width, 1008 / height], dtype=torch.float32)
    if mode == "box":
        boxes = torch.tensor(objects, dtype=torch.float32)
        if boxes.shape != (len(objects), 4):
            raise ValueError("Expected boxes as (x1, y1, x2, y2)")
        return {"input_boxes": (boxes * scale.repeat(2))[None]}

    if not all(1 <= len(row) <= 32 for row in objects):
        raise ValueError("Expected 1 to 32 clicks per object")
    # Match the C++ tracker by repeating each object's last click and label.
    count = max(map(len, objects))
    padded = [list(row) + [row[-1]] * (count - len(row)) for row in objects]
    clicks = torch.tensor(padded, dtype=torch.float32)
    if clicks.shape != (len(objects), count, 3):
        raise ValueError("Expected clicks as (x, y, label)")
    labels = clicks[..., 2]
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected clicks as (x, y, 1 for positive or 0 for negative)")
    return {
        "input_points": (clicks[..., :2] * scale)[None],
        "input_labels": labels.long()[None],
    }


class Tracker(Engine):
    """One reusable box or points plan."""

    def __init__(self, plan, mode, *, mask_threshold=0.3):
        if not 0 <= mask_threshold <= 1:
            raise ValueError("Mask threshold must be between zero and one")
        if mode == "box":
            inputs = {"input_boxes": (1, -1, 4)}
        elif mode == "points":
            inputs = {"input_points": (1, -1, -1, 2), "input_labels": (1, -1, -1)}
        else:
            raise ValueError("Tracker mode must be box or points")
        self.mode = mode
        self.mask_threshold = mask_threshold
        super().__init__(plan, {**inputs, "pred_masks": (1, -1, 3, 288, 288), "iou_scores": (1, -1, 3)})

    @torch.inference_mode()
    def segment(self, rgb, objects, *, prompt_size=None):
        """Return a uint8 label map with object IDs starting at 1.

        Supply one (x1, y1, x2, y2) box or a list of (x, y, label) clicks per
        object. Set prompt_size to (width, height) when drawing on a preview.
        """
        inputs = _prompts(self.mode, objects, prompt_size or rgb.shape[1::-1])
        with torch.cuda.stream(self.stream):
            outputs = self._run(rgb, **inputs)
            best = outputs["iou_scores"][0].argmax(dim=-1)
            rows = torch.arange(len(objects), device=best.device)
            logits = outputs["pred_masks"][0, rows, best]
            return _label_map(logits, rgb.shape[:2], self.mask_threshold)
