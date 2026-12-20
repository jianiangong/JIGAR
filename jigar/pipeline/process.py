import os
import signal
import subprocess


def run_bounded(command, *, timeout, **kwargs):
    if timeout is None:
        return subprocess.run(command, **kwargs)
    if timeout <= 0:
        raise ValueError("runtime.stage_timeout_s must be positive or null")

    import sys

    return subprocess.run(
        [sys.executable, "-m", "jigar.pipeline.process", str(timeout), *command], **kwargs
    )


def main():
    import sys

    timeout = float(sys.argv[1])
    command = sys.argv[2:]
    p = subprocess.Popen(command, start_new_session=True)
    try:
        return p.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        print("STAGE_TIMEOUT_OR_INTERRUPT: terminated complete worker group", flush=True)
        return 124


if __name__ == "__main__":
    raise SystemExit(main())
