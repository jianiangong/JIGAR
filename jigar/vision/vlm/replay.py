"""Offline replay of frozen image prompts and shape verdicts, with input checks."""

from functools import lru_cache
from pathlib import Path

from ...pipeline.io import read_json, sha


@lru_cache(maxsize=1)
def _load(path):
    return read_json(path)


def record(case, cfg):
    data = _load(cfg["vlm"]["replay_file"])
    row = data.get(case["id"])
    if not row or sha(case["image"]) != row.get("image_sha256"):
        raise ValueError(f"No matching frozen VLM response for {case['id']}")
    return row


def review(case, cfg, images):
    row = record(case, cfg)
    actual = {Path(p).name: sha(p) for p in images}
    if actual != row["review_images"]:
        raise ValueError(
            "The FLUX input or output differs from the frozen review pair. "
            "Check the model and environment or use a separate live run."
        )
    verdict = row["verdict"]
    if verdict not in {"fail", "uncertain", "no_obvious_error"}:
        raise ValueError("Unexpected frozen review verdict")
    return {"verdict": verdict, "reason": "Replayed from the matching review images"}
