"""CPU preparation then one exclusive calibration job; no automatic scientific expansion."""
import subprocess,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 env={**os.environ,'PYTHONPATH':'src'}
 subprocess.run(['.venv/bin/python','-u','research/phase3g/prepare.py'],cwd=ROOT,env=env,check=True)
 assert (ROOT/'results/phase3g/data-v2/seal.json').exists()
 subprocess.run(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs','research/phase3g/jobs-calibration.json','--log-dir','results/phase3g/queue-calibration'],cwd=ROOT,env=env,check=True)
if __name__=='__main__':main()
