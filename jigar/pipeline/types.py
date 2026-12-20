from dataclasses import dataclass
from pathlib import Path


@dataclass
class Case:
    image: str | Path
    id: str | None = None
    vlm: str | Path | None = None
    hand_mask: str | Path | None = None
    object_mask: str | Path | None = None
    inpaint_image: str | Path | None = None
    object_rgba: str | Path | None = None


class PipelineError(RuntimeError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__("JIGAR failed; see " + summary["summary_path"])
