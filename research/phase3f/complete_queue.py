"""Wait for owned serial follow-up, then stronger Anchor control and frozen confirmation."""
import subprocess,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads((ROOT/p).read_text())
def main():
 out=ROOT/'results/phase3f/completion-control-v1';out.mkdir(exist_ok=False)
 while not (ROOT/'results/phase3f/control-v1/driver.json').exists():time.sleep(5)
 pid=read('results/phase3f/control-v1/driver.json')['pid']
 while True:
  p=Path(f'/proc/{pid}')
  if not p.exists() or (p/'stat').read_text().split()[2]=='Z':break
  assert b'run_phase3b0_jobs.py' in (p/'cmdline').read_bytes();time.sleep(5)
 jobs=read('results/phase3f/control-v1/jobs.json');missing=[j['output'] for j in jobs if not (ROOT/j['output']/'seal.json').exists()]
 (out/'preceding.json').write_text(json.dumps({'missing':missing,'waited_pid':pid},indent=2));assert not missing,'Independent preceding branch failed; manual review required, no automatic retry'
 names=[]
 if read('results/phase3f/control-v1/decision.json')['continue_mixed']:names.append(('train-anchor-memory',['research/phase3f/train.py','--structure','anchor','--objective','memory']))
 if read('results/phase3f/control-v1/decision.json')['continue_mixed']:names.append(('trained-storage-v1',['research/phase3f/trained_storage.py']))
 names += [('confirmation-v1',['research/phase3f/quality.py','--role','confirmation']),('matmamba-v1',['research/phase3f/matmamba.py'])]
 pending=[{'output':'results/phase3f/'+n,'resume':False,'command':c+['--output','results/phase3f/'+n]} for n,c in names];(out/'jobs.json').write_text(json.dumps(pending,indent=2));f=(out/'driver.log').open('x');p=subprocess.Popen(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs',str((out/'jobs.json').relative_to(ROOT)),'--log-dir','results/phase3f/queue-confirmation'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);(out/'driver.json').write_text(json.dumps({'pid':p.pid,'start_unix':time.time()}));print(p.pid)
if __name__=='__main__':main()
