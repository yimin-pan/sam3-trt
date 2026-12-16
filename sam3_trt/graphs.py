"""Optional graph partitions for repeated prompts and interactive refinement."""

import torch


class ImageEncoder(torch.nn.Module):
    """Only the three pyramid levels and final position grid used by text PCS."""

    def __init__(self, detector):
        super().__init__()
        self.encoder = detector.vision_encoder

    def forward(self, pixel_values):
        result = self.encoder(pixel_values)
        return (*result.fpn_hidden_states[:-1], result.fpn_position_encoding[-2])


class PromptDecoder(torch.nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, feature0, feature1, feature2, position, input_ids, attention_mask):
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

        # Sam3Model drops the last pyramid level and only uses the final
        # remaining position grid for text-only detection.
        vision = Sam3VisionEncoderOutput(
            fpn_hidden_states=(feature0, feature1, feature2, None),
            fpn_position_encoding=(None, None, position, None),
        )
        out = self.detector(
            vision_embeds=vision, input_ids=input_ids, attention_mask=attention_mask
        )
        return out.pred_masks, out.pred_logits, out.presence_logits, out.semantic_seg


class Refinement(torch.nn.Module):
    """Single-object click refinement with an optional mask-logit prior."""

    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    def forward(self, pixel_values, input_points, input_labels, prior, has_prior):
        model = self.tracker
        features = model.get_image_embeddings(pixel_values)
        sparse, dense = model.prompt_encoder(input_points, input_labels, None, prior)
        empty = model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)
        masks, *_ = model.mask_decoder(
            image_embeddings=features[-1],
            image_positional_embeddings=model.get_image_wide_positional_embeddings(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=torch.where(has_prior, dense, empty),
            multimask_output=False,
            high_resolution_features=features[:-1],
        )
        return masks
