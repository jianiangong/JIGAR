from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from .io import read_json, write_json, sha
from .artifacts import outputs
from .registry import backend_for


def main():
    jobpath = Path(sys.argv[1]).resolve()
    job = read_json(jobpath)
    stage = job["stage"]
    start = time.perf_counter()
    stop = threading.Event()
    peak = [0.0]
    samples = []

    def monitor():
        while not stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                used = sum(
                    float(line.split(",")[1])
                    for line in result.stdout.splitlines()
                    if line.split(",")[0].strip() == str(os.getpid())
                )
                peak[0] = max(peak[0], used)
                samples.append([round(time.perf_counter() - start, 3), used])
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            stop.wait(0.5)

    thread = threading.Thread(target=monitor, daemon=True)
    if stage not in ("vlm", "completion_review"):
        thread.start()
    records = []
    load_error = None
    try:
        try:
            backend = backend_for(stage)
            model = backend.load_model(job["config"], job["items"])
        except Exception as exc:
            load_error = exc
            traceback.print_exc()
        load_s = time.perf_counter() - start
        print(f"MODEL_LOAD stage={stage} seconds={load_s:.3f} success={load_error is None}", flush=True)

        def process_item(item):
            case = item["case"]
            root = Path(case["root"])
            t = time.perf_counter()
            state = dict(stage=stage, case=case["id"], fingerprint=item["fingerprint"], status="running")
            write_json(root / "status" / f"{stage}.json", state)
            try:
                if load_error:
                    raise RuntimeError(f"Model load failed: {load_error}") from load_error
                print("CASE_START", case["id"], flush=True)
                backend.run_case(model, case, job["config"], stage=stage)
                state["outputs"] = {
                    p: sha(root / p) for p in outputs(stage, case["id"], job["config"], case=case)
                }
                state["status"] = "success"
            except Exception as exc:
                state.update(status="failed", error=str(exc))
                traceback.print_exc()
            state["duration_s"] = time.perf_counter() - t
            write_json(root / "status" / f"{stage}.json", state)
            print("CASE_END", case["id"], state["status"], flush=True)
            return state

        workers = (
            job["config"].get(stage, {}).get("max_workers", 1)
            if stage in ("vlm", "completion_review")
            else 1
        )
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(stage + ".max_workers must be a positive integer")
        workers = min(workers, max(1, len(job["items"])))
        fail_fast = job.get("fail_fast", False)

        def skipped(item):
            case = item["case"]
            state = dict(stage=stage, case=case["id"], status="skipped", reason="fail_fast")
            write_json(Path(case["root"]) / "status" / f"{stage}.json", state)
            return state

        if workers == 1:
            stopped = False
            for item in job["items"]:
                state = skipped(item) if stopped else process_item(item)
                records.append(state)
                stopped = stopped or (fail_fast and state["status"] == "failed")
        elif fail_fast:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vlm") as executor:
                pending = {}
                done = {}
                next_index = 0
                stopped = False
                while pending or (next_index < len(job["items"]) and not stopped):
                    while not stopped and len(pending) < workers and next_index < len(job["items"]):
                        pending[executor.submit(process_item, job["items"][next_index])] = next_index
                        next_index += 1
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in ready:
                        index = pending.pop(future)
                        state = future.result()
                        done[index] = state
                        stopped = stopped or state["status"] == "failed"
                records = [
                    done[i] if i in done else skipped(item) for i, item in enumerate(job["items"])
                ]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vlm") as executor:
                records = list(executor.map(process_item, job["items"]))
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=6)
    success = all(r["status"] == "success" for r in records) and bool(records)
    write_json(
        job["result"],
        dict(
            status="success" if success else "failed",
            model_load_s=load_s,
            model_load_count=0 if load_error or model is None else 1,
            case_count=len(records),
            results=records,
            concurrency=workers,
            duration_s=time.perf_counter() - start,
            peak_process_MiB=peak[0] if samples else None,
        ),
    )
    if samples:
        write_json(jobpath.with_suffix(".memory.json"), samples)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
