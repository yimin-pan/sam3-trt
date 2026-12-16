"""Batch-one SAM 3 PCS inference from a local plan and tokenizer.json."""

from functools import lru_cache

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn.functional import interpolate

from .runtime import Engine, _label_map


def load_tokenizer(path):
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as error:
        # The Rust bindings report file and JSON errors as plain exceptions.
        raise OSError(f"Cannot load tokenizer {path}: {error}") from error
    eos = "<|endoftext|>"
    pad_id = tokenizer.token_to_id(eos)
    if pad_id is None or tokenizer.token_to_id("<|startoftext|>") is None:
        raise ValueError("Expected the SAM 3 CLIP tokenizer")
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=32, pad_id=pad_id, pad_token=eos)

    @lru_cache(maxsize=64)
    def encode(text):
        tokens = tokenizer.encode(text)
        if len(tokens.ids) != 32 or sum(tokens.attention_mask) <= 2:
            raise ValueError("Expected 1 to 30 text tokens")
        return torch.tensor([tokens.ids, tokens.attention_mask], dtype=torch.int64)

    return encode


def _scores(outputs):
    return (outputs["pred_logits"].sigmoid() * outputs["presence_logits"].sigmoid())[0]


def _instances(outputs, size, threshold, mask_threshold):
    scores = _scores(outputs)
    keep = scores > threshold
    scores = scores[keep]
    if not scores.numel():
        return np.empty((0, *size), np.uint8), np.empty(0, np.float32)
    masks = outputs["pred_masks"][:, keep].sigmoid()
    masks = interpolate(masks, size, mode="bilinear", align_corners=False)[0]
    return (masks > mask_threshold).byte().mul_(255).cpu().numpy(), scores.cpu().numpy()


class Detector(Engine):
    """One reusable PCS context. Serialize calls on each instance."""

    def __init__(self, plan, tokenizer, *, threshold=0.5, mask_threshold=0.5):
        if not 0 <= threshold <= 1 or not 0 <= mask_threshold <= 1:
            raise ValueError("Thresholds must be between zero and one")
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.encode = load_tokenizer(tokenizer)
        super().__init__(plan, {
            "input_ids": (1, 32),
            "attention_mask": (1, 32),
            "pred_masks": (1, 200, 288, 288),
            "pred_logits": (1, 200),
            "presence_logits": (1, 1),
            "semantic_seg": (1, 1, 288, 288),
        })

    def _predict(self, rgb, text_prompt):
        ids, attention = self.encode(text_prompt)
        return self._run(rgb, input_ids=ids[None], attention_mask=attention[None])

    @torch.inference_mode()
    def instances(self, rgb, text_prompt, threshold=None):
        """Return overlapping uint8 masks [N,H,W] (0/255) and scores [N]."""
        threshold = self.threshold if threshold is None else threshold
        if not 0 <= threshold <= 1 or not 0 <= self.mask_threshold <= 1:
            raise ValueError("Thresholds must be between zero and one")
        with torch.cuda.stream(self.stream):
            outputs = self._predict(rgb, text_prompt)
            return _instances(outputs, rgb.shape[:2], threshold, self.mask_threshold)

    @torch.inference_mode()
    def labels(self, rgb, text_prompt):
        """Return the native demo's uint8 instance map with zero for background."""
        with torch.cuda.stream(self.stream):
            outputs = self._predict(rgb, text_prompt)
            keep = (_scores(outputs) >= self.threshold).nonzero().flatten()
            logits = outputs["pred_masks"][0, keep]
            return _label_map(logits, rgb.shape[:2], self.mask_threshold, (keep + 1).byte())

    @torch.inference_mode()
    def semantic(self, rgb, text_prompt):
        """Return the binary mask from the PCS semantic head."""
        if "semantic_seg" not in self.dtypes:
            raise ValueError("This PCS plan has no semantic_seg output")
        with torch.cuda.stream(self.stream):
            logits = self._predict(rgb, text_prompt)["semantic_seg"]
            mask = interpolate(logits, rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            return (mask.sigmoid_() > self.mask_threshold).byte().mul_(255).cpu().numpy()

    def segment(self, rgb, text_prompt):
        """Return the foreground union and number of accepted instances."""
        masks, _ = self.instances(rgb, text_prompt)
        return masks.max(axis=0, initial=0), len(masks)
