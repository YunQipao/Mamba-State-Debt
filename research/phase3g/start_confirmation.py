"""Start only after frozen lock and successful primary pilot gates; no test tuning."""
import hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 lock=json.loads((ROOT/'research/phase3g/CONFIRMATION_LOCK.json').read_text())
 for name,h in lock['source_artifact_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
 for run in ('dynamic-weighted-pilot-v1','memory-dynamic-pilot-v1'):
  p=ROOT/'results/phase3g'/run;assert (p/'seal.json').exists(),run+' incomplete'
  summary=json.loads((p/'summary.json').read_text());assert summary['status'] in ('PASS','COMPLETE_WITH_REJECTIONS')
  gates=json.loads((p/'gates.json').read_text());counts={}
  for g in gates:
   if run=='memory-dynamic-pilot-v1' and g['task'] in lock['dynamic_memory_blocked_tasks']:continue
   key=(g['kind'],g.get('case','full'),g.get('task','wiki'),g.get('gap',128));a,b=counts.get(key,(0,0));counts[key]=(a+int(not g['pass']),b+1)
  assert all(a/b<=.25 for a,b in counts.values()),('Pilot numeric rejection stop',counts)
 assert json.loads((ROOT/'results/phase3g/dynamic-weighted-pilot-v1/shadow-local-gate.json').read_text())['pass']
 events=[json.loads(s) for p in (ROOT/'results/phase3g').glob('queue-*/events.jsonl') for s in p.read_text().splitlines()];used=sum(r['seconds'] for r in events if r['event']=='exit');assert used<18000,'Reserve half the10h budget for bounded confirmation; review before expansion'
 subprocess.run(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs','research/phase3g/jobs-confirmation.json','--log-dir','results/phase3g/queue-confirmation'],cwd=ROOT,env={**os.environ,'PYTHONPATH':'src'},check=True)
if __name__=='__main__':main()
