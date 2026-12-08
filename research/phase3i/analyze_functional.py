"""Secondary family-clustered functional boundaries, with unfiltered Full competence."""
import argparse,collections,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from istats import boot
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();folder=ROOT/a.run;sealed=json.loads((folder/'seal.json').read_text())['files'];assert all(hashlib.sha256((folder/n).read_bytes()).hexdigest()==m['sha256'] for n,m in sealed.items());rr=json.loads((folder/'rows.json').read_text());ability=json.loads((folder/'full-ability.json').read_text());gg=json.loads((folder/'gates.json').read_text());summary=json.loads((folder/'summary.json').read_text());cfg=json.loads((folder/'provenance.json').read_text())['config'];requested=(4 if cfg.get('role')=='discovery' else 32) if summary['mode']=='memory' else 16;out={'run':a.run,'scope':'Secondary structured tasks. Family-level paired bootstrap;95% descriptive intervals, no new corrected primary hypothesis or task-quality-matched causal claim. Native rejects retained without replacement.','full_ability':{},'cells':[],'gates':{}}
 for g in gg:
  k=g['kind'];out['gates'].setdefault(k,{'pass':0,'fail':0});out['gates'][k]['pass' if g['pass'] else 'fail']+=1
 for task in sorted({r['task'] for r in ability}):
  ar=[r for r in ability if r['task']==task];out['full_ability'][task]={'correct':sum(r['correct'] for r in ar),'inputs':len(ar),'accuracy':float(np.mean([r['correct'] for r in ar])),'competence_pass':bool(np.mean([r['correct'] for r in ar])>=.4)}
 keys=('task','placement','case','query','strategy') if summary['mode']=='memory' else ('task','case','strategy');groups=collections.defaultdict(list)
 for r in rr:groups[tuple(r[k] for k in keys)].append(r)
 for key,v in sorted(groups.items()):
  cell=dict(zip(keys,key));byfam=collections.defaultdict(list)
  for r in v:byfam[r['family_id']].append(r)
  complete={f:vv for f,vv in byfam.items() if {r['variant'] for r in vv}=={0,1}};count=len(complete);cell.update(families=count,requested_families=requested,numeric_coverage=count/requested,rows=len(v))
  if summary['mode']=='memory':
   for metric in ('correct','answer_nll','logit_contrast'):
    values=[np.mean([r[metric] for r in vv]) for vv in complete.values()];d=[np.mean([r[metric]-r['full'][metric] for r in vv]) for vv in complete.values()]
    if values:cell[metric]={'mean':float(np.mean(values)),'difference_from_full':boot(d)}
   cell['full_on_common']=float(np.mean([r['full']['correct'] for vv in complete.values() for r in vv])) if complete else None
   cell['status']='VALID_SECONDARY' if cell['numeric_coverage']>=.75 and out['full_ability'][cell['task']]['competence_pass'] else 'BLOCKED_ABILITY_OR_COVERAGE'
  else:
   for metric in ('first_correct','second_correct','joint_correct'):
    if complete:cell[metric]=boot([np.mean([r[metric] for r in vv]) for vv in complete.values()])
   cell['status']='VALID_SECONDARY' if cell['numeric_coverage']>=.75 else 'BLOCKED_COVERAGE'
  out['cells'].append(cell)
 if summary['mode']=='generation':
  for task in out['full_ability']:
   full=[c for c in out['cells'] if c['task']==task and c['strategy']=='always_full_own_history'];out['full_ability'][task]['free_first_accuracy']=full[0]['first_correct']['mean'] if full else None;out['full_ability'][task]['free_second_accuracy']=full[0]['second_correct']['mean'] if full else None
 out.update(source_git=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_seal_sha256=hashlib.sha256((folder/'seal.json').read_bytes()).hexdigest());dest=ROOT/a.output;assert not dest.exists();dest.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'full':out['full_ability'],'gates':out['gates'],'cells':len(out['cells'])},indent=2))
if __name__=='__main__':main()
