"""Sequential review controller: explicit prerequisites, resource waits, no push."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['validation','test'],required=True);p.add_argument('--output',required=True);p.add_argument('--gradient-output',default='results/private/review-gradient-v3');p.add_argument('--selection');p.add_argument('--calibration-130');p.add_argument('--calibration-370');p.add_argument('--gradient-gate');a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);start=time.time();events=[]
def log(obj):
 events.append({**obj,'unix_time':time.time()});(out/'events.json').write_text(json.dumps(events,indent=2)+'\n');print(json.dumps(obj),flush=True)
def wait_free():
 consecutive=0;waiting=time.time();log({'event':'wait_for_exclusive_gpu','minimum_idle_seconds':30})
 while consecutive<7:
  q=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
  free=q.returncode==0 and not any(s.strip().isdigit() for s in q.stdout.splitlines());consecutive=consecutive+1 if free else 0
  if time.time()-start>8*3600:raise RuntimeError('Review controller wall budget exhausted')
  if consecutive<7:time.sleep(5)
 log({'event':'gpu_available','wait_seconds':time.time()-waiting})
def execute(command,directory,profile,retry=False):
 target=ROOT/directory
 if (target/'summary.json').exists() and (target/'seal.json').exists():log({'event':'skip_complete','directory':directory});return
 for attempt in range(1,101):
  wait_free();env={**os.environ,'PYTHONPATH':'src','TRITON_F32_DEFAULT':'ieee'}
  if profile:env['STATE_DEBT_SCAN_PRECISION']=profile
  else:env.pop('STATE_DEBT_SCAN_PRECISION',None)
  cmd=['.venv/bin/python','-u',*command];
  if retry and target.exists():cmd+=['--resume']
  logfile=out/(Path(directory).name+f'-attempt{attempt}.log');before=time.time();log({'event':'start','directory':directory,'command':cmd,'attempt':attempt})
  with logfile.open('w') as f:result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
  log({'event':'exit','directory':directory,'returncode':result.returncode,'wall_seconds':time.time()-before,'logfile':str(logfile.relative_to(ROOT))})
  if result.returncode==0:return
  text=logfile.read_text()
  if retry and ('GPU contention' in text or 'exclusive GPU' in text):continue
  raise RuntimeError('Review child failed; inspect retained log '+str(logfile.relative_to(ROOT)))
 raise RuntimeError('Resource retries exhausted; no incomplete run accepted')
if a.mode=='validation':
 forward=json.loads((ROOT/'results/private/review-forward-v1/summary.json').read_text());assert forward['fp64_cumsum_passed'] and forward['negative_detected']
 execute(['tests/precision_review.py','--mode','gradient','--output',a.gradient_output],a.gradient_output,None)
 gate=json.loads((ROOT/'results/private/review-model-v1/summary.json').read_text());assert gate['status']=='PASS'
 for size in ['130','370']:
  directory='results/private/recall-validation-'+size+'-v2';execute(['src/recall_review.py','--mode','validation','--model','mamba2-'+size+'m','--output',directory],directory,'fp64_cumsum',retry=True)
else:
 if not a.selection:raise ValueError('Test needs frozen selection')
 for required in ['results/private/calibration-review-130-v1/summary.json','results/private/calibration-review-370-v1/summary.json','results/private/calibration-historical16-v1/summary.json','results/private/recall-data-test-v1/summary.json','results/private/review-pretest-verification.json']:
  assert json.loads((ROOT/required).read_text())['status']=='PASS', required
 for size,cal in [('130',a.calibration_130),('370',a.calibration_370)]:
  directory='results/private/recall-test-'+size+'-v1';command=['src/recall_review.py','--mode','test','--model','mamba2-'+size+'m','--selection',a.selection,'--output',directory]
  if cal:command+=['--calibration-file',cal]
  if a.gradient_gate:command+=['--gradient-gate',a.gradient_gate]
  execute(command,directory,'fp64_cumsum',retry=True)
log({'event':'complete','wall_seconds':time.time()-start})
