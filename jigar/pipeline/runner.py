from __future__ import annotations
import fcntl
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
from .types import Case, PipelineError
from .config import ROOT, configuration, worker_environment
from .artifacts import STAGES, DEFAULT_STAGES, ENVIRONMENTS, outputs, inputs, resolved_stages
from .io import read_json, write_json, sha
from .cache import fingerprint, cached, code_digest


def prepare_cases(cases, output):
    records = []
    seen = set()
    for entry in cases:
        case = (
            entry
            if isinstance(entry, Case)
            else Case(**entry)
            if isinstance(entry, dict)
            else Case(entry)
        )
        image = Path(case.image).expanduser().resolve()
        cid = case.id or image.stem
        if (
            not isinstance(cid, str)
            or not re.fullmatch(r"[\w-][\w.-]*", cid)
            or cid in {".", "..", "_runs", "latest_run.json"}
        ):
            raise ValueError(f"Unsafe case id: {cid!r}")
        if cid in seen:
            raise ValueError(f"Duplicate case id: {cid}")
        if not image.is_file():
            raise FileNotFoundError(image)
        seen.add(cid)
        records.append((case, image, cid))
    result = []
    for case, image, cid in records:
        root = output / cid
        dest = root / "input" / (cid + image.suffix.lower())
        dest.parent.mkdir(parents=True, exist_ok=True)
        if image != dest and (not dest.exists() or sha(image) != sha(dest)):
            shutil.copy2(image, dest)
        provided = {}
        mappings = {
            "vlm": "VLM_description.json",
            "hand_mask": "hoi_segment/original/hand_mask.png",
            "object_mask": "hoi_segment/original/object_mask.png",
            "inpaint_image": f"inpaint/{cid}_flux_raw_full.png",
            "object_rgba": "hoi_segment/obj_inpaint_segment/object_rgba.png",
        }
        for key, relative in mappings.items():
            source = getattr(case, key)
            if source:
                source = Path(source).expanduser().resolve()
                if not source.is_file():
                    raise FileNotFoundError(source)
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if source != target and (not target.exists() or sha(source) != sha(target)):
                    shutil.copy2(source, target)
                provided[key] = str(source)
        record = dict(
            id=cid, image=str(dest), source_image=str(image), root=str(root), provided=provided
        )
        if any(k in provided for k in ("hand_mask", "object_mask")):
            for name in ("hand_object_mask.png", "hand_object_rgba.png"):
                (root / "hoi_segment/original" / name).unlink(missing_ok=True)
        write_json(root / "input/record.json", record)
        result.append(record)
    return result


def run(
    cases,
    output_dir,
    *,
    config=None,
    stages=None,
    mode="stage",
    gpu=0,
    overwrite=False,
    keep_going=True,
    _prepared_records=None,
):

    if isinstance(cases, (str, Path, Case, dict)):
        cases = [cases]
    stages = resolved_stages(DEFAULT_STAGES if stages is None else stages)
    if not stages or any(s not in STAGES for s in stages) or len(set(stages)) != len(stages):
        raise ValueError("Stages must be unique members of " + str(STAGES))
    if stages != sorted(stages, key=STAGES.index):
        raise ValueError("Stages must follow pipeline order")
    if mode not in ("stage", "case"):
        raise ValueError("mode must be stage or case")
    if "," in str(gpu) or not str(gpu).strip():
        raise ValueError("One GPU per runner; use separate output roots for multiple GPUs")
    cfg = configuration(config)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("Another JIGAR run is using " + str(output))
    started = time.time()
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    run_dir = output / "_runs" / run_id
    run_dir.mkdir(parents=True)
    summary = dict(
        run_id=run_id,
        mode=mode,
        gpu=str(gpu),
        stages=stages,
        jobs=[],
        success=True,
        summary_path=str(run_dir / "summary.json"),
    )
    try:
        records = prepare_cases(list(cases), output) if _prepared_records is None else _prepared_records
        if not records:
            raise ValueError("No cases supplied")
        summary["cases"] = [r["id"] for r in records]
        write_json(run_dir / "config.json", cfg)
        code = code_digest()
        failed = {}
        from . import completion, segmentation_retry

        cfg["_runner_gpu"] = str(gpu)
        protected = {
            r["id"]
            for r in records
            if not overwrite and "completion_review" in stages and completion.ready(r, cfg, code)
        }
        segmentation_rescue = (
            segmentation_retry.enabled(cfg) and "segment_inpaint" in stages and "align_inpaint" in stages
        )
        groups = (
            [(s, records) for s in stages]
            if mode == "stage"
            else [(s, [r]) for r in records for s in stages]
        )
        dependencies = {
            "vlm": [],
            "segment_original": ["vlm"],
            "inpaint": ["vlm", "segment_original"],
            "segment_inpaint": ["vlm", "segment_original", "inpaint"],
            "align_inpaint": ["segment_inpaint", "inpaint", "segment_original"],
            "completion_review": ["vlm", "segment_original", "inpaint"],
            "wilor": [],
            "hoi_preprocess": ["segment_original"],
            "hoi_reconstruct": ["segment_original", "wilor", "hoi_preprocess"],
            "hoi_split": ["hoi_reconstruct"],
            "hoi_fit": ["hoi_split", "hoi_reconstruct"],
            "hoi_reshape": ["hoi_split", "hoi_reconstruct", "segment_inpaint", "align_inpaint"],
            "hoi_finalize": ["hoi_reconstruct", "hoi_fit", "hoi_reshape"],
        }
        for index, (stage, group) in enumerate(groups):
            pending = []
            for case in group:
                cid = case["id"]
                if cid in protected and stage in completion.COMPLETION_STAGES:
                    summary["jobs"].append(dict(stage=stage, case=cid, status="cached_selected_attempt"))
                    continue
                deps = list(dependencies[stage])
                if stage == "hoi_reshape" and "completion_review" in stages:
                    deps.append("completion_review")
                if stage == "hoi_reshape" and (case.get("provided", {}).get("object_rgba")):
                    deps = [s for s in deps if s not in ("align_inpaint", "completion_review")]
                if stage == "hoi_reshape":
                    from ..vision.completion_review.shape_gate import use_split

                    if use_split(case, cfg):
                        deps = [s for s in deps if s not in ("segment_inpaint", "align_inpaint")]
                blocked = [s for s in deps if (cid, s) in failed]
                try:
                    if blocked:
                        raise RuntimeError("Failed dependencies: " + ",".join(blocked))
                    sig = fingerprint(stage, case, cfg, code)
                    if not overwrite and cached(stage, case, sig):
                        summary["jobs"].append(dict(stage=stage, case=cid, status="cached"))
                        continue
                    pending.append(dict(case=case, fingerprint=sig))
                except Exception as exc:
                    failed[cid, stage] = str(exc)
                    summary["success"] = False
                    state = dict(stage=stage, case=cid, status="blocked", error=str(exc))
                    write_json(Path(case["root"]) / "status" / f"{stage}.json", state)
                    summary["jobs"].append(state)
            if pending:
                jobfile = run_dir / f"{index:02d}_{stage}.json"
                log = jobfile.with_suffix(".log")
                resultfile = jobfile.with_suffix(".result.json")
                write_json(
                    jobfile,
                    dict(
                        stage=stage,
                        config=cfg,
                        items=pending,
                        result=str(resultfile),
                        fail_fast=not keep_going
                        and not (
                            stage in ("segment_inpaint", "align_inpaint")
                            and ("completion_review" in stages or segmentation_rescue)
                        ),
                    ),
                )
                command = [
                    cfg["environments"][ENVIRONMENTS[stage]],
                    "-m",
                    "jigar.pipeline.worker",
                    str(jobfile),
                ]
                print(f"[{stage}] {len(pending)} case(s); log: {log}", flush=True)
                with log.open("w") as stream:
                    try:
                        from .process import run_bounded

                        proc = run_bounded(
                            command,
                            cwd=ROOT,
                            env=worker_environment(gpu),
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            timeout=cfg.get("runtime", {}).get("stage_timeout_s", 21600),
                        )
                        code_rc = proc.returncode
                    except OSError as exc:
                        stream.write(str(exc))
                        code_rc = -1
                    except subprocess.TimeoutExpired:
                        stream.write("\nStage timeout: terminated worker process group.\n")
                        code_rc = -2
                result = read_json(resultfile) if resultfile.exists() else {}
                summary["jobs"].append(
                    dict(
                        stage=stage,
                        cases=[p["case"]["id"] for p in pending],
                        exit_code=code_rc,
                        log=str(log),
                        **result,
                    )
                )
                for item in pending:
                    case = item["case"]
                    statefile = Path(case["root"]) / "status" / f"{stage}.json"
                    if not cached(stage, case, item["fingerprint"]):
                        failed[case["id"], stage] = "Worker failed; see " + str(log)
                        summary["success"] = False
                        state = read_json(statefile) if statefile.exists() else {}
                        if state.get("status") not in ("failed", "skipped") or (
                            state.get("status") == "failed"
                            and state.get("fingerprint") != item["fingerprint"]
                        ):
                            write_json(
                                statefile,
                                dict(
                                    stage=stage,
                                    case=case["id"],
                                    fingerprint=item["fingerprint"],
                                    status="failed",
                                    exit_code=code_rc,
                                    error=failed[case["id"], stage],
                                ),
                            )
                if code_rc:
                    summary["success"] = False
            if stage == "align_inpaint" and segmentation_rescue:
                events, recovered = segmentation_retry.resolve(group, cfg, code, run_dir, run)
                summary["jobs"].extend(events)
                for cid in recovered:
                    for key in ("segment_inpaint", "align_inpaint"):
                        failed.pop((cid, key), None)
                if recovered:
                    summary.setdefault("segmentation_recovered", []).extend(recovered)
            if stage == "completion_review":
                summary["jobs"].extend(completion.resolve(group, cfg, code, run_dir, run))
                for case in group:
                    cid = case["id"]
                    if completion.ready(case, cfg, code):
                        recovered = [
                            s
                            for s in (*completion.COMPLETION_STAGES, "completion_review")
                            if (cid, s) in failed
                        ]
                        for s in recovered:
                            failed.pop((cid, s), None)
                        if recovered:
                            summary.setdefault("recovered", []).append(
                                dict(
                                    case=cid,
                                    stages=recovered,
                                    selection=str(Path(case["root"]) / "completion/selection.json"),
                                )
                            )
                    else:
                        failed[cid, stage] = (
                            "No accepted completion; see completion/review.json and selection.json"
                        )
            summary["success"] = not bool(failed)
            write_json(run_dir / "summary.json", summary)

            recoverable = (
                all(s in ("segment_inpaint", "align_inpaint") for _, s in failed)
                and (
                    "completion_review" in stages or (segmentation_rescue and stage == "segment_inpaint")
                )
                and stage in ("segment_inpaint", "align_inpaint")
            )
            if failed and not keep_going and not recoverable:
                break
        summary["duration_s"] = time.time() - started
        attempted = {(entry["case"], entry["stage"]) for entry in summary["jobs"] if "case" in entry}
        attempted.update(
            (cid, entry["stage"]) for entry in summary["jobs"] for cid in entry.get("cases", [])
        )
        for stage in stages:
            for case in records:
                if (case["id"], stage) not in attempted:
                    summary["jobs"].append(
                        dict(case=case["id"], stage=stage, status="skipped", reason="fail_fast")
                    )
        summary["failures"] = [dict(case=c, stage=s, error=e) for (c, s), e in failed.items()]
        write_json(run_dir / "summary.json", summary)
        write_json(output / "latest_run.json", summary)
        if not summary["success"]:
            raise PipelineError(summary)
        return summary
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
