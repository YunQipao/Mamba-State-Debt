"""Immutable job list, exclusive GPU worker budget and self-only interruption."""
import argparse,json,os,subprocess,time,signal,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def gpu_pids():
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True);return [int(s.strip()) for s in text.splitlines() if s.strip()]
def used():
 events={}
 for p in (ROOT/'results/private/evidence-driven-redesign').rglob('events.jsonl'):
  for line in p.read_text().splitlines():
   r=json.loads(line)
   if r['event']=='exit':events[(r['unix_time'],r['output'])]=r['seconds']
 return sum(events.values())
def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args();jp=ROOT/a.jobs;jraw=jp.read_bytes();jobs=json.loads(jraw);logs=ROOT/a.log_dir;logs.mkdir(exist_ok=False,parents=True);(logs/'jobs.json').write_bytes(jraw);env={**os.environ,'PYTHONPATH':'src','TRITON_F32_DEFAULT':'ieee','STATE_DEBT_SCAN_PRECISION':'fp64_cumsum'}
 def log(event,**kw):
  r={'event':event,'unix_time':time.time(),**kw};line=json.dumps(r);print(line,flush=True)
  with (logs/'events.jsonl').open('a') as f:f.write(line+'\n')
 for job in jobs:
  target=ROOT/job['output']
  if (target/'seal.json').exists():
   previous=json.loads((target/'provenance.json').read_text());assert previous['config']['command']==job['command'],'Existing completion belongs to a different command';log('skip',output=job['output'],reason='existing matching command+seal; no rerun');continue
  assert not target.exists(),'Partial exists: preserve and review, no overwrite/rerun'
  assert jp.read_bytes()==jraw,'Job configuration changed'
  left=43200-used();assert left>180,'Twelve-hour budget exhausted or too little reserve'
  waiting=time.monotonic()
  while gpu_pids():time.sleep(5)
  time.sleep(5)
  if gpu_pids():raise RuntimeError('GPU newly occupied, no worker started')
  command=['.venv/bin/python','-u',*job['command']];log('start',output=job['output'],command=command,wait_seconds=time.monotonic()-waiting,budget_remaining_seconds=left,job_file_sha256=hashlib.sha256(jraw).hexdigest());start=time.monotonic();contention=False;timeout=False;path=logs/(Path(job['output']).name+'.log');peak=0
  with path.open('x') as f:
   child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   while child.poll() is None:
    pids=gpu_pids()
    if len(pids)>1 or time.monotonic()-start>left-60:
     contention=len(pids)>1;timeout=not contention;os.killpg(child.pid,signal.SIGTERM);break
    mem=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',');peak=max(peak,float(mem[0]))
    with (logs/'telemetry.jsonl').open('a') as t:t.write(json.dumps({'unix_time':time.time(),'worker_pid':child.pid,'memory_used_mib':float(mem[0]),'utilization_percent':float(mem[1])})+'\n')
    time.sleep(2)
   code=child.wait()
  log('exit',output=job['output'],seconds=time.monotonic()-start,returncode=code,contention=contention,budget_timeout=timeout,sampled_peak_mib=peak,log=str(path.relative_to(ROOT)))
  if code or not (target/'seal.json').exists():raise RuntimeError('Preserved incomplete worker; review '+str(path))
if __name__=='__main__':main()
