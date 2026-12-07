"""Run the bounded auxiliary only after main confirmation finishes, within budget."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 stop=time.monotonic()+10800
 while not (ROOT/'results/phase3g/confirmation-memory-v1/seal.json').exists():
  assert time.monotonic()<stop,'Mainline did not complete; do not start auxiliary'
  time.sleep(10)
 events=[json.loads(s) for p in (ROOT/'results/phase3g').glob('queue-*/events.jsonl') for s in p.read_text().splitlines()];used=sum(r['seconds'] for r in events if r['event']=='exit');assert used<18000,'Keep at least5h from10h budget for bounded auxiliary; otherwise omit with reason'
 subprocess.run(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs','research/phase3g/jobs-auxiliary.json','--log-dir','results/phase3g/queue-auxiliary'],cwd=ROOT,env={**os.environ,'PYTHONPATH':'src'},check=True)
if __name__=='__main__':main()
