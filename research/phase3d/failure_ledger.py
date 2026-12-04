"""Post-exit inventory of failed partials; never fabricate original completion seals."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from review_provenance import capture,write,seal,sha
from run_phase3a_queue import gpu_compute_count
assert gpu_compute_count()==0,'Do not inventory running applications'
raw=ROOT/'results/phase3d';out=raw/'failure-ledger-v1';out.mkdir(exist_ok=False)
partials=[p for p in raw.iterdir() if p.is_dir() and (p/'provenance.json').exists() and not (p/'seal.json').exists() and p!=out]
files=[p for directory in partials for p in directory.rglob('*') if p.is_file()]
files += [p for p in raw.glob('queue-*/*') if p.is_file()]+list(raw.glob('*.log'))+[raw/'telemetry.jsonl']
files=[p for p in files if p.exists() and not p.name.startswith('._')]
write(out/'provenance.json',capture({'scope':'Post-exit forensic inventory, not original failed-run completion','observed_unix':time.time()},
 ['research/phase3d/failure_ledger.py','research/phase3d/D2_STOP_DECISION.md',*[str(p.relative_to(ROOT)) for p in files]],cuda=False))
reasons={'gate-v1':'Factory treated Block as mixer; fixed separately.','gate-v2':'Logits window mismatch in test harness; fixed separately.',
 'gate-v3':'Native causal Conv channel-last stride constraint; process-local layout fix, no numeric kernel patch.',
 'gate-v4':'Random adjoint stress elementwise failure retained. Actual LM VJP later accepted in a separate run.',
 'functional-gate-v1':'94/96 whole-model carried-state LoRA gradients failed original relative tolerance. D2 not run.',
 'performance-v1':'Intentionally stopped: peak measurement retained diagnostic logits/cache snapshots. Partial timings retained; v2 removes diagnostic residency and measures fresh-prefix reset.'}
write(out/'summary.json',{'status':'PARTIAL_FAILURES_PRESERVED','partial_runs':[
 {'directory':str(p.relative_to(ROOT)),'reason':reasons.get(p.name,'See original queue error; no successful completion claimed.'),
  'original_provenance_sha256':sha(p/'provenance.json'),'completion_seal_missing':True} for p in partials],
 'files':{str(p.relative_to(ROOT)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files},
 'scope':'Hashes observed after process exit. Original partial files unchanged, no retrospective original seal inserted.'});seal(out);print(out)
