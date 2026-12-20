from __future__ import annotations
import base64
import mimetypes
import os
import time
from pathlib import Path
from ...pipeline.io import read_json, write_json


def load_model(cfg, items):
    if all(item["case"].get("provided", {}).get("vlm") for item in items):
        return None
    if cfg["vlm"].get("replay_file"):
        return None
    from openai import OpenAI

    key = os.environ.get(cfg["vlm"]["api_key_env"])
    if not key:
        raise RuntimeError("Set " + cfg["vlm"]["api_key_env"] + " in the environment or JIGAR/.env")
    return OpenAI(api_key=key, base_url=cfg["vlm"]["base_url"], max_retries=0)


def validate_description(data, *, require_recommendation=False):
    from .parser import parse_bbox_2d
    from .recommendation import resolve_recommendation

    desc = data.get("description", data)
    if not isinstance(desc, dict):
        raise ValueError("VLM description must be an object")
    for key in ("hand_bbox_2d", "object_bbox_2d"):
        if parse_bbox_2d(desc.get(key)) is None:
            raise ValueError("Invalid or missing " + key)
    for key in ("description_1", "description_2", "description_3", "soft_description", "occluded_part"):
        if not isinstance(desc.get(key), str) or not desc[key].strip():
            raise ValueError("Missing " + key)
    resolve_recommendation(desc, required=require_recommendation)
    return desc


def run_case(model, case, cfg, *, stage=None):
    from PIL import Image, ImageDraw
    from .parser import PROMPT_TEXT, parse_vlm_description, union_bboxes_2d, parse_bbox_2d

    root = Path(case["root"])
    image = Path(case["image"])
    c = cfg["vlm"]
    path = root / "VLM_description.json"
    if case.get("provided", {}).get("vlm"):
        data = read_json(path)
        desc = validate_description(data)
    elif c.get("replay_file"):
        from .replay import record
        from .recommendation import resolve_recommendation

        desc = validate_description(record(case, cfg), require_recommendation=True)
        write_json(
            path,
            dict(
                description=desc,
                model=c["model"],
                backend="frozen",
                recommendation=resolve_recommendation(desc),
            ),
        )
    else:
        encoded = base64.b64encode(image.read_bytes()).decode()
        content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mimetypes.guess_type(image)[0] or 'image/png'};base64,{encoded}"
                },
            },
            {"type": "text", "text": PROMPT_TEXT},
        ]
        for attempt in range(c["retries"]):
            try:
                reply = model.chat.completions.create(
                    model=c["model"],
                    messages=[{"role": "user", "content": content}],
                    timeout=c["timeout"],
                )
                raw = reply.choices[0].message.content
                desc = parse_vlm_description(raw)
                validate_description(desc, require_recommendation=True)
                break
            except Exception:
                if attempt + 1 == c["retries"]:
                    raise
                time.sleep(attempt + 1)
        desc["union_bbox_2d"] = str(union_bboxes_2d(desc["hand_bbox_2d"], desc["object_bbox_2d"]))
        from .recommendation import resolve_recommendation

        write_json(
            path,
            dict(
                question=PROMPT_TEXT,
                description=desc,
                raw_response=raw,
                model=c["model"],
                source_image=str(image),
                backend="Qwen API",
                recommendation=resolve_recommendation(desc),
            ),
        )
    im = Image.open(image).convert("RGB")
    draw = ImageDraw.Draw(im)
    for key, color in [("hand_bbox_2d", "red"), ("object_bbox_2d", "lime")]:
        box = parse_bbox_2d(desc[key])
        coords = [
            box[0] * im.width / 1000,
            box[1] * im.height / 1000,
            box[2] * im.width / 1000,
            box[3] * im.height / 1000,
        ]
        draw.rectangle(coords, outline=color, width=3)
    im.save(root / "VLM_bbox_overlay.png")
