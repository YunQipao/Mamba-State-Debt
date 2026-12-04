"""Serial, exclusive GPU jobs with atomic row resume where the runner supports it."""
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from run_phase3a_queue import gpu_compute_count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--log-dir", required=True)
    a = p.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())
    logs = Path(a.log_dir)
    logs.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "PYTHONPATH":"src", "TRITON_F32_DEFAULT":"ieee", "STATE_DEBT_SCAN_PRECISION":"fp64_cumsum"}
    def log(event, **values):
        entry = json.dumps({"event":event, "unix_time":time.time(), **values})
        print(entry, flush=True)
        with (logs/"events.jsonl").open("a") as file:
            file.write(entry+"\n")
    for job in jobs:
        target=Path(job["output"])
        if (target/"seal.json").exists():
            continue
        for _ in range(100):
            start_wait=time.monotonic()
            while gpu_compute_count():
                time.sleep(10)
            time.sleep(5)
            if gpu_compute_count():
                continue
            attempt=job["command"][:]
            original=target
            if target.exists():
                if job["resume"]:
                    attempt.append("--resume")
                else:
                    original=target.with_name(target.name+"-attempt-"+str(time.time_ns()))
                    attempt[attempt.index("--output")+1]=str(original)
            log("start",output=str(original),wait_seconds=time.monotonic()-start_wait,command=attempt)
            path=logs/(original.name+"-"+str(time.time_ns())+".log")
            started=time.monotonic()
            contention=False
            with path.open("x") as file:
                child=subprocess.Popen([".venv/bin/python","-u",*attempt],env=env,stdout=file,
                                       stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    if gpu_compute_count()>1:
                        contention=True
                        try:
                            os.killpg(child.pid,signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        break
                    time.sleep(2)
                code=child.wait()
            log("exit",output=str(original),seconds=time.monotonic()-started,
                returncode=code,contention=contention,log=str(path))
            if (original/"seal.json").exists() and code==0:
                break
            if not (contention or "exclusive GPU" in path.read_text() or "GPU contention" in path.read_text()):
                raise RuntimeError(f"Review application error in {path}")
        else:
            raise RuntimeError("GPU retries exhausted")


if __name__=="__main__":
    main()
