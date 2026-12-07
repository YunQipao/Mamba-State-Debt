"""Separately registered paired-memory extension statistics, not new primary NLP tests."""
from hcommon import *
import importlib.util
_spec=importlib.util.spec_from_file_location('phase3h_registered_statistics',Path(__file__).with_name('analyze.py'));_stats=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_stats);boot=_stats.boot
import numpy as np

def main():
 directory='results/phase3h/path-memory-v1';cfg,out=init('results/phase3h/path-analysis-v1',[directory+'/seal.json','research/phase3h/PATH_MEMORY_PROTOCOL.md'],cuda=False);rr=json.loads((ROOT/directory/'rows.json').read_text());fa=json.loads((ROOT/directory/'full-ability.json').read_text());cases=['head-joint','stateonly-joint','head-gradient','stateonly-gradient','bass96','coordinate96','full-noD'];cells=[];contrasts=[];completeness={}
 for task in ('color','digit','direction'):
  full=[r for r in fa if r['task']==task];assert len(full)==128;ability=np.mean([r['correct'] for r in full]);source=[r for r in rr if r['task']==task];idx={(r['family_id'],r['variant'],r['case'],r['strategy']):r for r in source};families=sorted({r['family_id'] for r in full});accepted=[f for f in families if all((f,v,c,s) in idx for v in (0,1) for c in cases for s in ('zero_natural','local_exact'))];status='CAPABILITY_BLOCKED' if ability<.4 else 'BLOCKED' if len(accepted)<48 else 'CONDITIONAL_ON_NUMERIC_ACCEPTANCE' if len(accepted)<64 else 'PASS';completeness[task]={'accepted':len(accepted),'requested':64,'full_correct_all128':sum(r['correct'] for r in full),'full_accuracy_unfiltered':float(ability),'status':status}
  for c in cases:
   for s in ('zero_natural','local_exact'):
    sub=[idx[f,v,c,s] for f in accepted for v in (0,1)];nll=[];acc=[];margin=[]
    for f in accepted:
     a=[idx[f,v,c,s] for v in (0,1)];nll.append(np.mean([r['answer_nll']-r['full']['answer_nll'] for r in a]));acc.append(np.mean([r['correct']-r['full']['correct'] for r in a]));margin.append(np.mean([r['logit_contrast']-r['full']['logit_contrast'] for r in a]))
    if sub:cells.append({'task':task,'case':c,'strategy':s,'status':status,'families':len(accepted),'correct':sum(r['correct'] for r in sub),'full_correct':sum(r['full']['correct'] for r in sub),'rows':len(sub),'delta_accuracy':boot(acc,.05/42),'delta_answer_nll':boot(nll,.05/42),'delta_logit_margin':boot(margin,.05/42),'gap_delta_nll':float(np.mean([r['gap_delta_nll'] for r in sub]))})
  for label,aa,bb in [('joint_path','stateonly-joint','head-joint'),('gradient_path','stateonly-gradient','head-gradient'),('state_axis','stateonly-joint','bass96')]:
   for s in ('zero_natural','local_exact'):
    values=[np.mean([idx[f,v,aa,s]['correct']-idx[f,v,bb,s]['correct'] for v in (0,1)]) for f in accepted];contrasts.append({'task':task,'contrast':label,'strategy':s,'status':status,'effect':boot(values,.05/18) if values else None})
 write(out/'analysis.json',{'completeness':completeness,'cells':cells,'contrasts':contrasts,'scope':'Separate prospective extension, not original NLP/statics primary family; Full competence unfiltered, paired comparison on common complete families.'});finish(out,{'status':'PASS','scope':'CPU derivation, no new selector or recovered-system claim; numeric-rejected families stay rejected.'})
if __name__=='__main__':main()
