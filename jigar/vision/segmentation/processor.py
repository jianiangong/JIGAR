# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
# Adapted from SAM 3's Sam3Processor by the JIGAR authors to resize masks
# in chunks and store binary masks on the CPU.
# This adaptation is distributed under the SAM License (licenses/SAM3-LICENSE.txt).

import torch
from sam3.model import box_ops
from sam3.model.data_misc import interpolate
from sam3.model.sam3_image_processor import Sam3Processor


@torch.inference_mode()
def binary_masks_cpu(logits, size, chunk_size=4):

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    masks = torch.empty((len(logits), 1, *size), dtype=torch.bool, device="cpu")
    for start in range(0, len(logits), chunk_size):
        probabilities = interpolate(
            logits[start : start + chunk_size].unsqueeze(1), size, mode="bilinear", align_corners=False
        ).sigmoid()
        masks[start : start + chunk_size].copy_((probabilities > 0.5).cpu())
        del probabilities
    return masks


class JIGARSam3Processor(Sam3Processor):
    @torch.inference_mode()
    def _forward_grounding(self, state):
        outputs = self.model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=self.find_stage,
            geometric_prompt=state["geometric_prompt"],
            find_target=None,
        )
        out_probs = outputs["pred_logits"].sigmoid()
        presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
        out_probs = (out_probs * presence_score).squeeze(-1)
        keep = out_probs > self.confidence_threshold
        scores = out_probs[keep]
        logits = outputs["pred_masks"][keep]
        boxes = box_ops.box_cxcywh_to_xyxy(outputs["pred_boxes"][keep])
        height, width = state["original_height"], state["original_width"]
        scale = torch.tensor([width, height, width, height]).to(self.device)
        boxes = boxes * scale[None, :]
        state.pop("masks_logits", None)
        state["masks"] = binary_masks_cpu(logits, (height, width))
        state["boxes"] = boxes
        state["scores"] = scores
        return state
