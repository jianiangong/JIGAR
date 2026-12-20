from importlib import import_module
from .artifacts import STAGES

BACKENDS = {
    "completion_review": "jigar.vision.completion_review.backend",
    "vlm": "jigar.vision.vlm.backend",
    "segment_original": "jigar.vision.segmentation.backend",
    "inpaint": "jigar.vision.inpaint.backend",
    "segment_inpaint": "jigar.vision.segmentation.backend",
    "align_inpaint": "jigar.vision.alignment.backend",
    "hoi_fit": "jigar.interaction.hand_mapping.backend",
    "wilor": "jigar.vision.hand_pose.backend",
    "hoi_preprocess": "jigar.interaction.hoi_preprocessing.backend",
    "hoi_reconstruct": "jigar.interaction.jig.backend",
    "hoi_split": "jigar.interaction.hoi_split.backend",
    "hoi_reshape": "jigar.interaction.regenerate.backend",
    "hoi_finalize": "jigar.interaction.finalize.backend",
}


def backend_for(stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    return import_module(BACKENDS[stage])
