"""Independent CPU checks of vector decomposition and controlled first-layer invariants."""
import json,sys,hashlib,subprocess,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='results/phase3h/state-identity-audit.json');args=parser.parse_args();result=[]
 for name in ('confirmation-dynamic130-v1','confirmation-dynamic370-v1'):
  p=ROOT/'results/phase3h'/name/'state-errors.json'
  if not p.exists():continue
  rows=json.loads(p.read_text());bad=[];maximum=0;first=0;fullcapacity=0
  for r in rows:
   for layer in r['layers']:
    for kind in ('conv','ssm'):
     x=layer[kind];maximum=max(maximum,x['identity_residual'])
     if x['identity_residual']>1e-10:bad.append([r['id'],r['case'],layer['layer'],kind,'vector_identity'])
     if layer['layer']==0:
      first=max(first,x['trajectory_relative_l2'])
      if x['trajectory_relative_l2']>2e-5:bad.append([r['id'],r['case'],0,kind,'same_layer0_local_input'])
     if r['case']=='full-noD':
      fullcapacity=max(fullcapacity,x['local_relative_l2'])
      if x['local_relative_l2']>2e-5:bad.append([r['id'],r['case'],layer['layer'],kind,'full_capacity_no_local_loss'])
  result.append({'run':name,'rows':len(rows),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'maximum_squared_vector_identity_residual':maximum,'first_layer_maximum_trajectory_relative_l2':first,'full_capacity_Dcontrol_maximum_local_relative_l2':fullcapacity,'status':'PASS' if not bad else 'FAIL','failures':bad})
 out=ROOT/args.output;assert not out.exists(),'Preserve prior audit; supply a new --output';out.write_text(json.dumps({'status':'PASS' if result and all(x['status']=='PASS' for x in result) else 'FAIL','runs':result,'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Double-precision vector identity supplemental arithmetic check1e-10, not a relaxed model tolerance; controlled state invariants use original relativeL2 2e-5.'},indent=2)+'\n');print(out)
 assert result and all(r['status']=='PASS' for r in result)
if __name__=='__main__':main()
