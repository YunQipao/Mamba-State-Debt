"""Run one Phase 3A job in an idle GPU window and resume its own interruptions."""
import argparse
import json
import os
import signal
import subprocess
import time

from pathlib import Path


def gpu_compute_count():
    command = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True, timeout=10)
    return sum(line.strip().isdigit() for line in output.splitlines())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wait-hours", default=20, type=float)
    args = parser.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    journal = args.log_dir / "queue.jsonl"

    def emit(event, **details):
        row = {"event": event, "unix_time": time.time(), **details}
        line = json.dumps(row)
        print(line, flush=True)
        with journal.open("a") as file:
            file.write(line + "\n")

    if (args.output / "seal.json").exists():
        emit("skip_sealed")
        return
    environment = {
        **os.environ, "PYTHONPATH": "src", "TRITON_F32_DEFAULT": "ieee",
        "STATE_DEBT_SCAN_PRECISION": "fp64_cumsum",
    }
    base = [".venv/bin/python", "-u", "src/phase3a_run.py",
            "--config", args.config, "--stage", args.stage, "--model", args.model, "--output", str(args.output)]
    deadline = time.monotonic() + args.wait_hours * 3600
    previous_attempts = len(list(args.log_dir.glob("attempt-*.log")))
    for i in range(previous_attempts, previous_attempts + 100):
        wait_start = time.monotonic()
        free_for = 0
        while free_for < 3:
            if time.monotonic() >= deadline:
                raise RuntimeError("GPU wait budget expired; completed rows preserved")
            free_for = free_for + 1 if gpu_compute_count() == 0 else 0
            if free_for < 3:
                time.sleep(5)
        emit("available", seconds=time.monotonic()-wait_start)
        command = base + (["--resume"] if args.output.exists() else [])
        path = args.log_dir / f"attempt-{i+1:03d}.log"
        emit("start", command=command, log=str(path), attempt=i+1)
        started = time.monotonic()
        contention = False
        with path.open("x") as file:
            child = subprocess.Popen(command, env=environment, stdout=file, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                while child.poll() is None:
                    if gpu_compute_count() > 1:
                        contention = True
                        emit("gpu_contention", own_process_group=child.pid)
                        try:
                            os.killpg(child.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                        break
                    time.sleep(2)
            finally:
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                returncode = child.wait()
        emit("exit", seconds=time.monotonic()-started, returncode=returncode, contention=contention)
        if (args.output / "seal.json").exists():
            return
        data = path.read_text()
        if not (contention or "exclusive GPU" in data or "GPU contention" in data):
            raise RuntimeError(f"Job stopped with implementation or input failure. See {path}")
    raise RuntimeError("Resource retry limit expired")


if __name__ == "__main__":
    main()
