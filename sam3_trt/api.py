"""NumPy interface to the shared C++/CUDA runtime through pybind11."""

from threading import Lock
from typing import NamedTuple

import numpy as np

from .tokenizer import load_tokenizer


def _bindings():
    # Export and plan building work without the compiled extension.
    try:
        import _sam3_trt
    except ModuleNotFoundError as error:
        if error.name != "_sam3_trt":
            raise
        raise ImportError(
            "The C++ runtime is missing. Run 'python -m pip install .' in the SAM 3 TRT folder."
        ) from error
    except ImportError as error:
        raise ImportError(
            f"Cannot load the SAM 3 C++ runtime ({error}). Check that the CUDA and TensorRT "
            "shared libraries used to build it are on the system library path."
        ) from error
    return _sam3_trt


class Instance(NamedTuple):
    bbox: tuple[int, int, int, int]
    mask: np.ndarray
    score: float


def _rgb(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty HWC RGB uint8 array")
    return np.ascontiguousarray(image)


def _check_threshold(value):
    if not 0 <= value <= 1:
        raise ValueError("Threshold must be between zero and one")


class Detector:
    """One serialized TensorRT context, optionally with a separate image encoder."""

    def __init__(self, plan, tokenizer, *, threshold=0.5, mask_threshold=0.5, encoder=None):
        _check_threshold(threshold)
        _check_threshold(mask_threshold)
        bindings = _bindings()
        self._lock = Lock()
        self._encode = load_tokenizer(tokenizer)
        self._model = bindings.PCS(
            str(plan), threshold, mask_threshold, "" if encoder is None else str(encoder)
        )

    def instances_many(self, rgb, prompts, threshold=None):
        """A list of independent scored crops per prompt, in request order."""
        if threshold is not None:
            _check_threshold(threshold)
        tokens = [self._encode(text) for text in prompts]
        with self._lock:
            rows = self._model.instances_many(_rgb(rgb), tokens, threshold)
        return [[Instance(*item) for item in row] for row in rows]

    def crops(self, rgb, text_prompt, threshold=None):
        """Each mask is relative to its (x, y, width, height) rectangle."""
        return self.instances_many(rgb, [text_prompt], threshold)[0]

    def instances(self, rgb, text_prompt, threshold=None):
        """Return full-resolution independent binary masks and per-instance scores."""
        items = self.crops(rgb, text_prompt, threshold)
        masks = np.zeros((len(items), *rgb.shape[:2]), np.uint8)
        scores = np.empty(len(items), np.float32)
        for index, (box, mask, score) in enumerate(items):
            x, y, w, h = box
            masks[index, y : y + h, x : x + w] = mask
            scores[index] = score
        return masks, scores

    def segment(self, rgb, text_prompt, threshold=None):
        """Return the foreground union and number of accepted instances."""
        if threshold is not None:
            _check_threshold(threshold)
        with self._lock:
            return self._model.segment(_rgb(rgb), self._encode(text_prompt), threshold)

    def labels(self, rgb, text_prompt):
        """Return the original demo label map, with one winner per pixel."""
        with self._lock:
            return self._model.map(_rgb(rgb), self._encode(text_prompt), False)

    def semantic(self, rgb, text_prompt):
        """Return a binary mask from the separate semantic head."""
        with self._lock:
            return self._model.map(_rgb(rgb), self._encode(text_prompt), True)


class Tracker:
    """Box and point plans return labels. Refinement returns a 0/255 mask."""

    def __init__(self, plan, mode, *, mask_threshold=None):
        if mode not in ("box", "points", "refine"):
            raise ValueError("Tracker mode must be box, points or refine")
        if mask_threshold is None:
            mask_threshold = 0.5 if mode == "refine" else 0.3
        _check_threshold(mask_threshold)
        self._lock = Lock()
        self.mode = mode
        bindings = _bindings()
        cls = bindings.Boxes if mode == "box" else bindings.Points
        self._model = cls(str(plan), mask_threshold)
        if mode != "box" and self._model.is_refinement != (mode == "refine"):
            raise ValueError(f"Expected a {mode} plan, got {plan}")

    def segment(self, rgb, objects, *, prompt_size=None, prior=None):
        """Supply a binary mask as prior to refine one object with labeled clicks."""
        image = _rgb(rgb)
        size = rgb.shape[1::-1] if prompt_size is None else prompt_size
        if len(size) != 2 or min(size) <= 0:
            raise ValueError("Prompt width and height must be positive")
        with self._lock:
            if prior is not None:
                if self.mode != "refine":
                    raise ValueError("Mask priors require a refinement plan")
                prior = np.ascontiguousarray(prior, dtype=np.uint8)
                if prior.ndim != 2 or not prior.size:
                    raise ValueError("Expected a nonempty 2D binary prior")
            if self.mode == "box":
                return self._model.segment(image, objects, size)
            return self._model.segment(image, objects, size, prior)
