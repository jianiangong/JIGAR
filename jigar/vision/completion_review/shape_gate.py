import base64
import json
import time
from pathlib import Path
from ...pipeline.io import read_json, write_json, sha

PROMPT = """Compare the original image (Image 1) with the edited image (Image 2).
The edit should reveal the object by removing its occluders.

Focus only on the object's overall shape. Ignore changes in color.

Report fail only if the edited object is clearly inconsistent with the
original. Allow plausible completion of hidden parts and minor shifts.
If the evidence is insufficient, report uncertain.

Return JSON only:
{
  "verdict": "fail | uncertain | no_obvious_error",
  "reason": "Brief visual explanation."
}"""


def use_split(case, cfg):
    if (cfg or {}).get("completion_review", {}).get("policy") != "reshape_gate":
        return False
    path = Path(case["root"]) / "completion/selection.json"
    return path.is_file() and read_json(path).get("downstream_route") == "split"


def parse(raw):
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() != "```":
            raise ValueError("Incomplete review JSON")
        text = "\n".join(lines[1:-1])
    d = json.loads(text)
    if not isinstance(d, dict) or d.get("verdict") not in ("fail", "uncertain", "no_obvious_error"):
        raise ValueError("Invalid review verdict")
    if not isinstance(d.get("reason"), str) or not d["reason"].strip():
        raise ValueError("Missing review reason")
    return d


def run_case(model, case, cfg):
    from PIL import Image
    from .backend import geometry_decision

    root = Path(case["root"])
    out = root / "completion"
    out.mkdir(exist_ok=True)
    write_json(out / "selection.json", dict(accepted=False, status="reviewing"))
    paths = [root / "inpaint/model_input.png", root / "inpaint/model_output.png"]
    content = [{"type": "text", "text": PROMPT}]
    for p in paths:
        with Image.open(p) as im:
            im.verify()
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
                },
            }
        )
    started = time.perf_counter()
    record = dict(
        status="running",
        prompt=PROMPT,
        model=cfg["vlm"]["model"],
        pair=[str(p) for p in paths],
        input_hashes={str(p): sha(p) for p in paths},
        api_attempts=[],
    )
    try:
        if cfg["vlm"].get("replay_file"):
            from ..vlm.replay import review

            judgement = review(case, cfg, paths)
            record["backend"] = "frozen"
        else:
            if model["client"] is None:
                from ..vlm.backend import load_model

                model["client"] = load_model(cfg, [{"case": {}}])
            c = cfg["vlm"]
            judgement = None
            for attempt in range(c["retries"]):
                t = time.perf_counter()
                event = dict(index=attempt + 1)
                try:
                    reply = model["client"].chat.completions.create(
                        model=c["model"],
                        messages=[{"role": "user", "content": content}],
                        timeout=c["timeout"],
                    )
                    event["raw_response"] = reply.choices[0].message.content
                    judgement = parse(event["raw_response"])
                    event["success"] = True
                    if reply.usage:
                        event["usage"] = reply.usage.model_dump()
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
        accepted = judgement["verdict"] == "no_obvious_error"
        if accepted:
            passed, reason = geometry_decision(root)
            record["geometry"] = dict(passed=passed, reason=reason)
            if not passed:
                raise ValueError("VLM passed but completion geometry rejected: " + reason)
        selection = dict(
            accepted=accepted,
            status="selected",
            downstream_route="reshape" if accepted else "split",
            attempt="original",
            verdict=judgement["verdict"],
            reason=judgement["reason"],
            requires_manual_review=judgement["verdict"] == "uncertain",
        )
        if accepted:
            selection.update(
                object_rgba="alignment/object_rgba.png",
                alignment="alignment/alignment.json",
                artifact_hashes={
                    p: sha(root / p) for p in ("alignment/object_rgba.png", "alignment/alignment.json")
                },
            )
        record.update(
            status="complete", decision=selection["downstream_route"], reason=judgement["reason"]
        )
        write_json(out / "selection.json", selection)
    except Exception as exc:
        record.update(status="error", error=str(exc))
        raise
    finally:
        record["duration_s"] = time.perf_counter() - started
        write_json(out / "review.json", record)
