"""Current-stage serial continuation; no recurring automation or remote publication."""
import argparse,json,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[2];start=time.time()
while True:
 try:
  proc=Path('/proc')/str(a.wait_pid);state=(proc/'stat').read_text().split()[2];cmd=(proc/'cmdline').read_bytes().decode().split('\0')
  if state=='Z' or 'research/phase3e/jobs-final.json' not in cmd:break
 except (OSError,UnicodeError):break
 time.sleep(5)
 if time.time()-start>14400:raise TimeoutError('Review stalled current-stage driver; no extra jobs launched')
missing=[j['output'] for j in json.loads((root/'research/phase3e/jobs-final.json').read_text()) if not (root/j['output']/'seal.json').exists()]
(root/'results/phase3e/final-to-extra.json').write_text(json.dumps({'wait_seconds':time.time()-start,'missing_seals':missing,'unix_time':time.time()},indent=2))
assert not missing,'Review failed main queue before launching extra diagnostics'
subprocess.run(['.venv/bin/python','-u','scripts/run_phase3b0_jobs.py','--jobs','research/phase3e/jobs-extra.json','--log-dir','results/phase3e/queue-extra'],cwd=root,check=True)
