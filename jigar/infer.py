"""Single-image JIGAR inference with a compact camera-frame export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .pipeline.artifacts import STAGES
from .pipeline.config import configuration
from .pipeline.io import read_json, write_json, sha
from .pipeline.preflight import doctor, plan
from .pipeline.runner import run
from .pipeline.types import Case, PipelineError
from .project_weights import from_config, release_paths


def settings(path, replay=None):
    machine = read_json(path)

    def absolute(key):
        return from_config(path, machine[key])

    # Each stage still runs in its own process, sharing the launching interpreter by default.
    py = {name: sys.executable for name in ("vlm", "segment", "inpaint", "wilor", "hoi", "hoi_split")}
    py.update(machine.get("python", {}))
    # Older machine files kept FLUX and SAM 3 in separate caches.
    hf_home = absolute("hf_home")
    split_cache = "flux_cache" in machine
    flux_home = absolute("flux_cache") / "huggingface" if split_cache else hf_home
    jig, split, u0 = release_paths(path, machine)
    wilor = absolute("wilor_root")
    shared = dict(
        hf_home=str(hf_home),
        hy3dshape_root=str(absolute("hy3dshape_root")),
        u0_base=str(u0),
    )
    vlm = {key: machine["vlm"][key] for key in ["model", "base_url", "api_key_env"]}
    if replay is not None:
        vlm["replay_file"] = str(replay.resolve())
    return configuration(
        dict(
            environments={**py, "align": py["segment"], "hoi_fit": py["hoi"], "finalize": py["vlm"]},
            vlm=vlm,
            wilor=dict(repo=str(wilor)),
            sam3_home=None if split_cache else str(hf_home),
            inpaint=dict(hf_home=str(flux_home)),
            hoi_reconstruct=dict(
                **shared,
                checkpoint=str(jig),
                mano_pkl=str(wilor / "mano_data/MANO_RIGHT.pkl"),
            ),
            hoi_reshape=shared,
            hoi_split=dict(checkpoint=str(split)),
        )
    )


def single_case(image, cfg):
    from PIL import Image

    if not image.is_file() or image.suffix.lower() not in {".png", ".jpeg", ".jpg", ".webp", ".bmp"}:
        raise ValueError("Supply one PNG, JPEG, WebP or BMP file")
    with Image.open(image) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("Supply one still image")
        im.verify()
    name = image.stem
    replay = cfg["vlm"].get("replay_file")
    if replay:
        from .vision.vlm.backend import validate_description
        from .vision.vlm.replay import record

        data = read_json(replay)
        if not isinstance(data, dict) or len(data) != 1:
            raise ValueError("Expected a replay file for exactly one image")
        name = next(iter(data))
        row = record({"image": image, "id": name}, cfg)
        validate_description(row, require_recommendation=True)
        if row.get("verdict") not in {"fail", "uncertain", "no_obvious_error"} or set(
            row.get("review_images", {})
        ) != {"model_input.png", "model_output.png"}:
            raise ValueError("Replay file has no valid completion review")
    if not re.fullmatch(r"[\w-][\w.-]*", name) or name in {"_runs", "latest_run.json"}:
        if replay:
            raise ValueError("Invalid replay ID")
        name = "image"
    return Case(image=image.resolve(), id=name)


def export_pair(case_root, output, backend):
    final = case_root / "final"
    state = read_json(case_root / "status/hoi_finalize.json")
    if (
        state["status"] != "success"
        or sha(final / "metadata.json") != state["outputs"]["final/metadata.json"]
    ):
        raise ValueError("Finalization is incomplete or stale")
    meta = read_json(final / "metadata.json")
    if meta["output_frame"] != "wilor" or meta["units"] != "meters":
        raise ValueError("Expected a WiLoR camera-frame result in metres")
    compact = {key: meta[key] for key in ("axes", "units", "output_frame", "object_source")}
    compact.update(vlm=backend, files={})
    for file in ("hand.ply", "object.ply"):
        digest = sha(final / file)
        if digest != meta["files"][file]["sha256"] or digest != state["outputs"]["final/" + file]:
            raise ValueError(f"Invalid final mesh {file}")
        compact["files"][file] = digest
    with tempfile.TemporaryDirectory(prefix=".jigar-pair-", dir=output.parent) as tmp:
        staged = Path(tmp) / "pair"
        staged.mkdir()
        for file in compact["files"]:
            shutil.copyfile(final / file, staged / file)
        write_json(staged / "metadata.json", compact)
        if output.exists():
            raise FileExistsError(f"Choose a new output directory. Found {output}")
        staged.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reconstruct hand.ply and object.ply from one RGB image."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/result"), help="A new result directory"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/local.json"))
    parser.add_argument("--gpu", type=int, default=0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live-vlm",
        action="store_true",
        help="Send image and completion pair to your configured VLM service",
    )
    mode.add_argument("--replay", type=Path, help="Read matching single-image VLM decisions locally")
    parser.add_argument(
        "--check", action="store_true", help="Validate input and setup without inference or VLM requests"
    )
    parser.add_argument(
        "--keep-work", action="store_true", help="Keep private intermediate files alongside the result"
    )
    args = parser.parse_args(argv)
    work = None
    try:
        if args.gpu < 0:
            raise ValueError("Choose a nonnegative GPU index")
        cfg = settings(args.config, args.replay)
        case = single_case(args.image.expanduser(), cfg)
        output = args.out.expanduser().resolve()
        if output.exists() and not args.check:
            raise FileExistsError(f"Choose a new output directory. Found {output}")
        checks = doctor(cfg, STAGES)
        missing = [key for key, value in checks.items() if not value]
        if missing:
            raise ValueError("Check these paths or credentials\n" + "\n".join(missing))
        if args.check:
            rows = plan([case], output, cfg, STAGES)
            problems = [r for r in rows if r.get("missing_inputs") or r.get("missing_external_inputs")]
            if problems:
                raise ValueError(json.dumps(problems, indent=2))
            print(f"Ready for one image and {len(rows)} stages. No inference or VLM requests made.")
            return 0
        output.parent.mkdir(exist_ok=True, parents=True)
        work = Path(tempfile.mkdtemp(prefix=".jigar-work-", dir=output.parent))
        run(case, work, config=cfg, stages=STAGES, gpu=args.gpu, mode="stage", keep_going=True)
        export_pair(work / case.id, output, "live" if args.live_vlm else "replay")
        print(f"Hand mesh    {output / 'hand.ply'}\nObject mesh  {output / 'object.ply'}")
        if args.keep_work:
            print(f"Private work directory  {work}")
        else:
            shutil.rmtree(work)
        return 0
    except (PipelineError, ValueError, KeyError, OSError, TypeError) as exc:
        print(f"JIGAR failed. {exc}", file=sys.stderr)
        if work:
            print(f"Private logs and intermediate images remain in {work}", file=sys.stderr)
        return 1
