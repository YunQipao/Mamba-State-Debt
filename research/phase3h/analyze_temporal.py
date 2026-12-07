"""Secondary nonoverlapping temporal diagnostics derived from stored cumulative windows."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def boot(v,alpha):
 v=np.asarray(v);rng=np.random.default_rng(1207108);z=v[rng.integers(0,len(v),(10000,len(v)))].mean(1);return {'mean':float(v.mean()),'ci':[float(np.quantile(z,alpha/2)),float(np.quantile(z,1-alpha/2))],'units':len(v),'alpha':alpha}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();result=[]
 for run in ('confirmation-dynamic130-v1','confirmation-dynamic370-v1'):
  source=ROOT/'results/phase3h'/run/'rows.json'
  if not source.exists():continue
  rr=json.loads(source.read_text());cases=sorted({r['case'] for r in rr});alpha=.05/(len(cases)*2*3)
  for case in cases:
   for strategy in ('local_exact','zero_natural'):
    sub=[r for r in rr if r['case']==case and r['strategy']==strategy]
    for start,end in ((1,8),(8,32),(32,128)):
     vals=[(end*r['windows'][str(end)]['delta_nll']-start*r['windows'][str(start)]['delta_nll'])/(end-start) for r in sub];result.append({'run':run,'case':case,'strategy':strategy,'prediction_tokens':[start+1,end],'effect':boot(vals,alpha) if vals else None,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
 out=ROOT/a.output;assert not out.exists();out.write_text(json.dumps({'cells':result,'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'python_numpy_version':np.__version__,'scope':'Secondary post-primary diagnostic, exact weighted difference of original cumulative windows; not replacing W8 success criterion or proving indefinite memory. Separate per-model families54/30 slots.'},indent=2)+'\n');print(out)
if __name__=='__main__':main()
