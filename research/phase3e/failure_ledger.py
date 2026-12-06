"""Forensic freeze of failed partials, never fabricate an original completion seal."""
import json,sys,time
from common import *

def main():
 cfg,out=init('results/phase3e/failure-ledger-v2',[],cuda=False);root=ROOT/'results/phase3e';partial=[];files={}
 candidates={p.parent for p in root.glob('*/provenance.json') if not (p.parent/'seal.json').exists() and p.parent!=out}
 candidates.add(root/'data-v1')
 if (root/'cpu-statistics-mac-v1').exists():candidates.add(root/'cpu-statistics-mac-v1')
 for path in sorted(candidates):
  rel=str(path.relative_to(ROOT));rec=json.loads((path/'provenance.json').read_text()) if (path/'provenance.json').exists() else None
  partial.append({'directory':rel,'original_provenance_present':rec is not None,'original_recorded_git':rec.get('git_commit') if rec else None,'original_completion_seal_present':False})
  for p in path.rglob('*'):
   if p.is_file():files[str(p.relative_to(ROOT))]={'sha256':sha(p),'bytes':p.stat().st_size}
 notes=[{'directory':'results/phase3e/data-v1','evidence':'CPU inventory requested48, available44; AssertionError(44,48). No predictions or prospective provenance produced. Error is transcribed from tool transcript; inventory file is original.'},{'directory':'results/phase3e/training-data-v1','evidence':"CPU preparation TypeError: int object is not subscriptable when a historical metric row contained tokens as an integer. Original provenance retained; direct-command stderr was in tool transcript, not a saved original logfile."},{'directory':'results/phase3e/discovery-v1','evidence':'Original queue stderr records Random1 scan-step relative-L2 4.9559705e-5 >2e-5. Nine completed strategies inherited byte-for-byte into v2 with source_run, Random1 rejected; no threshold change.'},{'directory':'results/phase3e/bf16-v1','evidence':'Three B1/128-step diagnostics recorded, then B16 rejected by old Session.feed batch1 contract. v2 runs only B16 via explicit inference_params path. Narrow failures persist.'}]
 notes.append({'directory':'results/phase3e/cpu-statistics-mac-v1','evidence':'Mac receipt creation stopped before tests because model-aware metadata capture imports unavailable transformers. Plain standalone4 tests passed on Mac; prospective server receipt passed. Forensic note is not original provenance.'})
 notes.append({'directory':'results/phase3e/queue-final','evidence':'SSH control stopped dispatching after completed confirmation. GPU idle and no matching runner observed. Preserved all seals and restarted only unsealed jobs in a detached driver; root cause not established.'})
 notes.append({'directory':'results/phase3e/analysis-v1','evidence':'CPU aggregate indexed wiki and trajectory rows by(intervention,id), causing KeyError nll after collision. Corrected task-aware key and created analysis-v2; no model predictions, thresholds or previous files changed.'})
 write(out/'summary.json',{'status':'PASS','partial_runs':partial,'files':files,'review_notes':notes,'scope':'Forensic integrity recorded now. Does NOT claim these partial runs completed or that missing original Git/provenance can be reconstructed.'});seal(out)
if __name__=='__main__':main()
