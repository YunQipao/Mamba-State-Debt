"""Complete bounded auxiliary, conditional quality-qualified timing, then stop GPU work."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'results/phase3g'
def run(*args):subprocess.run(['.venv/bin/python','-u',*args],cwd=ROOT,env={**os.environ,'PYTHONPATH':'src'},check=True)
def main():
 deadline=time.monotonic()+14400
 while not (RAW/'causal-joint-v1/seal.json').exists():
  assert time.monotonic()<deadline,'Auxiliary failed or timeout; review immutable failure before continuing'
  time.sleep(10)
 run('research/phase3g/analyze.py','--output','analysis-v1');a=json.loads((RAW/'analysis-v1/analysis.json').read_text());qualified=[n for n in ('bass-112','sparr-112','sparfull-112') if a['static_confirmation'][n]['joint_usability_pass']];jobs=[]
 if qualified:
  for batch in (1,16,32):
   for engine in ('native','state-full',qualified[0]):
    out=f'results/phase3g/execution-{engine}-b{batch}-v1';jobs.append({'output':out,'resume':False,'command':['research/phase3g/execution.py','--engine',engine,'--batch',str(batch),'--output',out]})
 else:print('No jointly usable compressed candidate; do not expand deployment timing.',flush=True)
 decision={'qualified_by_frozen_static_gate':qualified,'fixed_priority':['bass-112','sparr-112','sparfull-112'],'selected':qualified[:1],'jobs':jobs,'scope':'Performance selects only on frozen functionality, not timed speed. Nonuniform compact layouts require fresh batch/scan/step/padded/Graph acceptance.'};(RAW/'performance-decision.json').write_text(json.dumps(decision,indent=2)+'\n');jobfile=RAW/'performance-jobs.json';jobfile.write_text(json.dumps(jobs,indent=2)+'\n')
 if jobs:
  used=a['resources']['exclusive_process_wall_seconds'];assert used<21600,'Stop resource expansion,10h budget reserve'
  try:run('scripts/run_phase3b0_jobs.py','--jobs',str(jobfile.relative_to(ROOT)),'--log-dir','results/phase3g/queue-performance')
  except subprocess.CalledProcessError as exc:(RAW/'performance-failure.json').write_text(json.dumps({'status':'BLOCKED','returncode':exc.returncode,'scope':'Preserve failed acceptance or execution; stop further performance expansion, no threshold change.'},indent=2)+'\n')
 (RAW/'stop-telemetry').write_text('Final GPU work stopped after bounded G scope.\n');time.sleep(2);run('research/phase3g/failure_ledger.py');directories=[str(p.parent.relative_to(ROOT)) for p in RAW.glob('*/provenance.json')];run('research/phase3g/verify_evidence.py','--allow-partials','--output','results/phase3g/integrity-v1.json',*sorted(directories));run('research/phase3g/analyze.py','--output','analysis-v2');run('research/phase3g/plot.py');print('G work stopped. Reports, sync, local commit and audited public export remain; no next research phase.',flush=True)
if __name__=='__main__':main()
