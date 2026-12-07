"""Independent data audits first, then serial official-primary/strong reference jobs."""
import subprocess,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 env={**os.environ,'PYTHONPATH':'src'}
 for args in [['research/phase3g/probe_data.py'],['research/phase3g/audit_data.py','--output','results/phase3g/data-audit-v1']]:subprocess.run(['.venv/bin/python','-u',*args],cwd=ROOT,env=env,check=True)
 assert json.loads((ROOT/'results/phase3g/data-audit-v1/summary.json').read_text())['status']=='PASS'
 subprocess.run(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs','research/phase3g/jobs-strong.json','--log-dir','results/phase3g/queue-strong'],cwd=ROOT,env=env,check=True)
if __name__=='__main__':main()
