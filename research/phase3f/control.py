"""CPU prospective conditional continuation. Never inspect confirmation predictions."""
import argparse,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads((ROOT/p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args();out=ROOT/'results/phase3f/control-v1';out.mkdir(exist_ok=False)
 while True:
  proc=Path(f'/proc/{a.wait_pid}')
  if not proc.exists():break
  stat=(proc/'stat').read_text().split()
  if stat[2]=='Z':break
  cmd=(proc/'cmdline').read_bytes();assert b'run_phase3b0_jobs.py' in cmd,'Do not wait for unrelated reused PID';time.sleep(5)
 expected=['discovery-v1','training-gate-v1','train-A-gradient-lm','train-B-joint-lm','train-anchor-lm','train-full-lm']
 assert all((ROOT/'results/phase3f'/n/'seal.json').exists() for n in expected),'Pilot failure; inspect raw log, no automatic retry'
 full=read('results/phase3f/discovery-v1/full-validation.json');fv=sum(r['nll'] for r in full)/len(full);trends={}
 for n in ('train-A-gradient-lm','train-B-joint-lm'):
  s=read('results/phase3f/'+n+'/summary.json');gap=s['initial_validation']['language_nll']-fv;recovery=(s['initial_validation']['language_nll']-s['best_score'])/gap;trends[n]={'gap':gap,'recovery':recovery,'pass':gap>0 and recovery>=.2}
 proceed=any(v['pass'] for v in trends.values());jobs=[]
 if proceed:
  for n,st,obj in [('C-gradient-memory','gradient','memory'),('D-joint-memory','joint','memory'),('full-memory','full','memory'),('gradient-staged','gradient','staged')]:
   name='train-'+n;jobs.append({'output':'results/phase3f/'+name,'resume':False,'command':['research/phase3f/train.py','--structure',st,'--objective',obj,'--output','results/phase3f/'+name]})
 jobs+=read('research/phase3f/jobs-diagnostics.json')+read('research/phase3f/jobs-execution.json');(out/'decision.json').write_text(json.dumps({'continue_mixed':proceed,'full_validation_nll':fv,'trends':trends,'scope':'Pre-registered validation20% gap-recovery only; no confirmation access, no new hyperparameter search'},indent=2));(out/'jobs.json').write_text(json.dumps(jobs,indent=2))
 f=(out/'driver.log').open('x');child=subprocess.Popen(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs',str((out/'jobs.json').relative_to(ROOT)),'--log-dir','results/phase3f/queue-followup'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);(out/'driver.json').write_text(json.dumps({'pid':child.pid,'start_unix':time.time()}));print(proceed,child.pid)
if __name__=='__main__':main()
