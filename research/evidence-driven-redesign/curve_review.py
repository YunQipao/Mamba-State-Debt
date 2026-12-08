"""Historical validation-curve reanalysis only; no old test reuse as new Confirmation."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 result=[];inputs={}
 for name in ['train-A-gradient-lm','train-B-joint-lm','train-C-gradient-memory','train-D-joint-memory']:
  d=ROOT/'results/phase3f'/name
  for f in ['steps.jsonl','validation.json','provenance.json','seal.json']:inputs[str((d/f).relative_to(ROOT))]=hashlib.sha256((d/f).read_bytes()).hexdigest()
  steps=[json.loads(l) for l in (d/'steps.jsonl').read_text().splitlines()];val=json.loads((d/'validation.json').read_text());curve=[]
  for r in val:
   ss=[s for s in steps if s['step']<=r['step']];curve.append({**r,'prediction_tokens':sum(s['prediction_tokens'] for s in ss),'summed_recorded_step_seconds':sum(s['seconds'] for s in ss),'language_tokens':sum(s['prediction_tokens'] for s in ss if not s['mixed']),'memory_tokens':sum(s['prediction_tokens'] for s in ss if s['mixed'])})
  result.append({'name':name,'curve':curve,'scope':'Past validation only, no intermediate independent test or new training; timing includes each recorded cold step, validation/evaluation time not fully included.'})
 out=ROOT/'results/private/evidence-driven-redesign/historical-curves-v1.json';assert not out.exists();out.write_text(json.dumps({'source_git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':inputs,'curves':result},indent=2)+'\n');print('historical curves',len(result))
if __name__=='__main__':main()
