"""Run only after immutable prospectively locked numerical and data gates."""
import json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 lock=json.loads((ROOT/'research/phase3h/CONFIRMATION_LOCK.json').read_text())
 for p,h in lock['source_seal_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
 g=json.loads((ROOT/'results/phase3h/decay-gate-v1/gates.json').read_text());dg=[x for x in g if x['kind']=='dormant_decay_fp64_reference'];assert all(x['pass'] for x in dg) and {x['task'] for x in dg}=={'color','digit','direction'},'New decay reference gate failed; do not run historical confirmation'
 v=json.loads((ROOT/'results/phase3h/validation-370-v1/gates.json').read_text());relevant=[x for x in v if x['test']!='full_segmented_noop'];assert relevant and all(x['pass'] for x in relevant),'370M relevant gate failed; require explicit scoped plan before extension'
 subprocess.run(['.venv/bin/python','-u','research/phase3h/hqueue.py','--jobs','research/phase3h/jobs-confirmation.json','--log-dir','results/phase3h/queue-confirmation'],cwd=ROOT,check=True)
if __name__=='__main__':main()
