"""CPU-only independent platform check of frozen Discovery fit, without reselecting it."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from istats import train
ROOT=Path(__file__).resolve().parents[2]
def main():
 original=json.loads((ROOT/'research/phase3i/PREDICTION_LOCK.json').read_text());rr=json.loads((ROOT/'results/phase3i/discovery-v1/rows.json').read_text());gg=json.loads((ROOT/'results/phase3i/gap-audit-v1/rows.json').read_text());idx={(r['id'],r['case']):r for r in gg};records=[]
 for r in rr:
  if r['strategy']!='local_exact' or r['case'] in original['feature_reference_blocked_cases'] or not r['feature_gate_pass']:continue
  g=idx[r['id'],r['case']]['gap_quality'];r['features'].update(gap_nll=g['nll'],gap_delta_nll=g['delta_nll'],gap_kl=g['kl_full_candidate']);records.append(r)
 check=train(records);diff={}
 for n,m in original['models'].items():
  if n=='configuration_mean':assert m==check['models'][n];continue
  other=check['models'][n];assert m['model']['alpha']==other['model']['alpha']
  for k in ('mean','scale','coef','intercept'):
   a=np.asarray(m['model'][k]);b=np.asarray(other['model'][k]);assert np.isfinite(a).all() and np.isfinite(b).all();np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10);diff[n+'/'+k]=float(np.max(abs(a-b)))
 result={'status':'PASS','numpy':np.__version__,'maximum_absolute_differences':diff,'git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Recomputes Discovery-only CPU fit to verify frozen coefficients; does not replace lock or use Confirmation. macOS NumPy2 emitted matmul FPU warnings although all outputs finite; Linux1.26 independently checked.'};out=ROOT/'results/phase3i/prediction-math-audit.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
