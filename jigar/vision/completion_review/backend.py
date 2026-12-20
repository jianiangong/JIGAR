import base64
import io
import json
import time
from pathlib import Path
from ...pipeline.io import read_json, write_json, sha

PROMPT = """Compare A (original HOI) and B (raw completion before alignment), showing the same crop.
Judge fidelity to the visible target, not a guessed object category.
Ignore ONE global translation, in-plane rotation and uniform scale change. Background pixels occupied solely
because of this drift are not hallucinations.
Allow removal of any foreground occluder (hands, arms or other objects) and plausible completion behind it.
Revealing hidden parts may change the overall silhouette; occlusion boundaries need not be preserved.
Reject only clear contradictions of target features already visible in A (e.g., changing the object category when A clearly supports its identity), added structure unexplained by occlusion or alignment,
or occluders remaining/fused into the target. Ignore minor boundary, lighting and background differences.
Return uncertain if evidence is insufficient; consistent means no clear contradiction found.
Return ONLY JSON:
{"verdict":"consistent|inconsistent|uncertain","reason":"brief explanation",
 "issues":[{"type":"visible_changed|unsupported_extension|occluder_remaining",
 "original_evidence":"evidence in A","completed_evidence":"contradiction in B",
 "location":[x1,y1,x2,y2]}]}
Locations use normalized 0..1000 crop coordinates. inconsistent requires a specific issue that remains after
accounting for global alignment; otherwise issues may be empty.
"""


def parse_review(raw):
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() != "```":
            raise ValueError("Incomplete review JSON fence")
        text = "\n".join(lines[1:-1])
    d = json.loads(text)
    if not isinstance(d, dict) or d.get("verdict") not in ("consistent", "inconsistent", "uncertain"):
        raise ValueError("Invalid review verdict")
    if not isinstance(d.get("reason"), str) or not d["reason"].strip():
        raise ValueError("Review requires reason")
    if not isinstance(d.get("issues"), list):
        raise ValueError("Review requires issues list")
    for issue in d["issues"]:
        if not isinstance(issue, dict) or issue.get("type") not in (
            "visible_changed",
            "unsupported_extension",
            "occluder_remaining",
        ):
            raise ValueError("Invalid review issue type")
        for k in ("original_evidence", "completed_evidence"):
            if not isinstance(issue.get(k), str) or not issue[k].strip():
                raise ValueError("Review issue requires image evidence")
        box = issue.get("location")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(
                isinstance(v, bool) or not isinstance(v, (float, int)) or not 0 <= v <= 1000 for v in box
            )
            or not (box[0] < box[2] and box[1] < box[3])
        ):
            raise ValueError("Invalid review issue location")
    if d["verdict"] == "inconsistent" and not d["issues"]:
        raise ValueError("Inconsistent verdict requires specific evidence")
    return d


def load_model(cfg, items):

    return {"client": None}


def pair_images(case, cfg):
    from PIL import Image

    root = Path(case["root"])
    cid = case["id"]
    out = root / "completion"
    out.mkdir(exist_ok=True)
    with Image.open(case["image"]) as im:
        a = im.convert("RGB")
    with Image.open(root / f"inpaint/{cid}_flux_raw_full.png") as im:
        b = im.convert("RGB")
    source_size = list(a.size)
    if a.size != b.size:
        raise ValueError("Review images must share original canvas")
    boxes = []
    for rel in (
        "hoi_segment/original/object_mask.png",
        "hoi_segment/original/hand_mask.png",
        "hoi_segment/obj_inpaint_segment/object_mask.png",
    ):
        with Image.open(root / rel) as m:
            if m.size != a.size:
                raise ValueError("Review mask canvas mismatch")
            box = m.convert("L").getbbox()
            if box:
                boxes.append(box)
    if not boxes:
        raise ValueError("No target region for review")
    x0 = min(x[0] for x in boxes)
    y0 = min(x[1] for x in boxes)
    x1 = max(x[2] for x in boxes)
    y1 = max(x[3] for x in boxes)
    pad = round(max(x1 - x0, y1 - y0) * cfg["completion_review"]["context_padding"])
    box = (max(0, x0 - pad), max(0, y0 - pad), min(a.width, x1 + pad), min(a.height, y1 + pad))
    a = a.crop(box)
    b = b.crop(box)
    max_side = cfg["completion_review"]["max_image_side"]
    a.thumbnail((max_side, max_side))
    b = b.resize(a.size)
    target = boxes[0]
    target_bbox = [
        round(1000 * (target[i] - box[i % 2]) / (box[2 + i % 2] - box[i % 2])) for i in range(4)
    ]
    content = [
        {
            "type": "text",
            "text": "The target visible-region bbox in image A is "
            + str(target_bbox)
            + " (normalized 0..1000); this is a locator, not a constraint on the completed extent.",
        }
    ]
    for label, im, name in [("A", a, "original"), ("B", b, "completed")]:
        path = out / f"review_{name}.png"
        im.save(path)
        stream = io.BytesIO()
        im.save(stream, format="PNG")
        content.extend(
            [
                {"type": "text", "text": "Image " + label},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
                    },
                },
            ]
        )
    return content, dict(
        crop_xyxy=list(box),
        review_size=list(a.size),
        source_canvas=source_size,
        target_bbox_2d=target_bbox,
        pair="original versus raw completed RGB; no mask overlay or category label",
    )


def geometry_decision(root):

    segment = read_json(root / "hoi_segment/obj_inpaint_segment/segment_summary.json")[
        "object_selection"
    ]
    if segment.get("rejected") and segment.get("retained_candidate_count") == 0:
        return False, "no_segmentation_candidate"
    aligned = read_json(root / "alignment/alignment.json")
    if aligned.get("acceptance_rule") != "original_pixel_coverage":
        raise ValueError("Rerun align_inpaint with the exact pixel coverage rule before review")
    if not aligned.get("selection_passed"):
        if not aligned.get("candidate_evaluations"):
            raise ValueError("Alignment did not finish candidate evaluation")
        return False, "pixel_coverage_failed"
    return True, "pixel_coverage_passed"


def run_case(model, case, cfg, *, stage=None):
    if cfg["completion_review"].get("policy") == "reshape_gate":
        from .shape_gate import run_case as run_gate

        return run_gate(model, case, cfg)
    root = Path(case["root"])
    out = root / "completion"
    out.mkdir(exist_ok=True)
    started = time.perf_counter()

    write_json(out / "selection.json", dict(accepted=False, status="reviewing"))
    for name in ("review_original.png", "review_completed.png"):
        (out / name).unlink(missing_ok=True)
    record = dict(
        status="running",
        api_attempts=[],
        model=cfg["vlm"]["model"],
        prompt=PROMPT,
        original_sha256=sha(case["image"]),
        completed_sha256=sha(root / f"inpaint/{case['id']}_flux_raw_full.png"),
    )
    write_json(out / "review.json", record)
    try:
        passed, reason = geometry_decision(root)
        record["geometry"] = dict(passed=passed, reason=reason)
        judgement = None
        if passed and cfg["completion_review"]["enabled"]:
            content, pair = pair_images(case, cfg)
            record["pair"] = pair
            if model["client"] is None:
                from ..vlm.backend import load_model as load_client

                model["client"] = load_client(cfg, [{"case": {}}])
            c = cfg["vlm"]
            for attempt in range(c["retries"]):
                t = time.perf_counter()
                event = {"index": attempt + 1}
                try:
                    reply = model["client"].chat.completions.create(
                        model=c["model"],
                        messages=[
                            {"role": "user", "content": [{"type": "text", "text": PROMPT}, *content]}
                        ],
                        timeout=c["timeout"],
                    )
                    event["raw_response"] = reply.choices[0].message.content
                    usage = getattr(reply, "usage", None)
                    if usage is not None and hasattr(usage, "model_dump"):
                        event["usage"] = usage.model_dump()
                    judgement = parse_review(event["raw_response"])
                    event["success"] = True
                except Exception as exc:
                    event.update(success=False, error=str(exc))
                    if attempt + 1 == c["retries"]:
                        raise
                finally:
                    event["duration_s"] = time.perf_counter() - t
                    record["api_attempts"].append(event)
                    write_json(out / "review.json", record)
                if judgement is not None:
                    break
                time.sleep(attempt + 1)
        record["judgement"] = judgement
        accept = passed and (judgement is None or judgement["verdict"] != "inconsistent")
        record.update(
            status="complete",
            decision="accept" if accept else "retry_soft",
            reason=reason
            if not passed
            else "review_disabled"
            if judgement is None
            else judgement["verdict"],
        )
        selection = dict(
            accepted=accept,
            status="selected" if accept else "retry_requested",
            attempt="original",
            requires_manual_review=bool(judgement and judgement["verdict"] == "uncertain"),
        )
        if accept:
            selection.update(
                object_rgba="alignment/object_rgba.png",
                alignment="alignment/alignment.json",
                artifact_hashes={
                    p: sha(root / p) for p in ("alignment/object_rgba.png", "alignment/alignment.json")
                },
            )
        write_json(out / "selection.json", selection)
    except Exception as exc:
        record.update(status="error", error=str(exc))
        raise
    finally:
        record["duration_s"] = time.perf_counter() - started
        write_json(out / "review.json", record)
