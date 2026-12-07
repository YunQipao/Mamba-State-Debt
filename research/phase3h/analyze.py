"""Frozen paired document/family statistics. No silent numeric filtering or test tuning."""
import argparse,collections,statistics
import numpy as np
from hcommon import *

def boot(values,alpha=.05,one_sided=False):
 v=np.asarray(values,dtype=float);assert len(v)>0;rng=np.random.default_rng(CFG['seed']);means=np.mean(v[rng.integers(0,len(v),size=(10000,len(v)))],axis=1);q=alpha if one_sided else alpha/2
 return {'mean':float(v.mean()),'ci':[float(np.quantile(means,q)),float(np.quantile(means,1-q))],'units':len(v),'alpha':alpha,'one_sided':one_sided}

def dynamic(directory,model):
 p=ROOT/directory
 if not (p/'seal.json').exists():return {'status':'NOT_RUN'}
 rr=json.loads((p/'rows.json').read_text());gg=json.loads((p/'gates.json').read_text());requested=80 if model=='mamba2-130m' else 40;indexed={(r['id'],r['case'],r['strategy']):r for r in rr};source=rows(CFG['data']+'/language-confirmation.jsonl')[:requested];result={'requested':requested,'gate_counts':dict(collections.Counter(str((g['kind'],g['pass'])) for g in gg)),'cases':{},'contrasts':[]};cases=sorted({r['case'] for r in rr})
 for case in cases:
  ids=[r['id'] for r in source if (r['id'],case,'local_exact') in indexed];result['cases'][case]={'accepted':len(ids),'status':'BLOCKED' if len(ids)<.75*requested else 'CONDITIONAL_ON_NUMERIC_ACCEPTANCE' if len(ids)<requested else 'PASS','strategies':{}}
  for strategy in ('zero_natural','local_exact'):
   result['cases'][case]['strategies'][strategy]={str(w):boot([indexed[i,case,strategy]['windows'][str(w)]['delta_nll'] for i in ids]) for w in (1,8,32,128)} if ids else {}
  if ids:result['cases'][case]['gap_delta_nll']=boot([indexed[i,case,'local_exact']['gap_quality']['delta_nll'] for i in ids])
 contrasts=[('joint_reduction','head-joint','stateonly-joint'),('retained_axis_difference','stateonly-joint','bass96'),('gradient_reduction','head-gradient','stateonly-gradient'),('D_suppression_trajectory','full-noD',None)] if model=='mamba2-130m' else [('gradient_reduction','head-gradient','stateonly-gradient'),('retained_axis_difference','stateonly-gradient','bass96'),('D_suppression_trajectory','full-noD',None)]
 for name,ac,bc in contrasts:
  ids=[r['id'] for r in source if (r['id'],ac,'local_exact') in indexed and (bc is None or (r['id'],bc,'local_exact') in indexed)];v=[indexed[i,ac,'local_exact']['windows']['8']['delta_nll']-(indexed[i,bc,'local_exact']['windows']['8']['delta_nll'] if bc else 0) for i in ids];e=boot(v,.05/len(contrasts)) if v else None;result['contrasts'].append({'name':name,'candidate':ac,'reference':bc or 'full','accepted':len(ids),'status':'BLOCKED' if len(ids)<.75*requested else 'SUPPORTED' if e['ci'][0]>.02 else 'NOT_SUPPORTED','effect':e})
 return result

def static(directory):
 p=ROOT/directory
 if not (p/'seal.json').exists():return {}
 rr=json.loads((p/'rows.json').read_text());index={(r['candidate'],r['id']):r for r in rr};names=sorted({r['candidate'] for r in rr});full=[r for r in rr if r['candidate']=='full'];result={}
 for name in names:
  if name=='full-null':continue
  wiki=[r for r in full if r['task']=='wiki'];nll=boot([index[name,r['id']]['nll']-r['nll'] for r in wiki],.05/16,True);memory={};qualified=nll['ci'][1]<=.1
  for task in ('color','digit','direction'):
   source=[r for r in full if r['task']==task];groups={}
   for r in source:groups.setdefault(r['family_id'],[]).append(index[name,r['id']]['correct']-r['correct'])
   assert all(len(v)==2 for v in groups.values());effect=boot([np.mean(v) for v in groups.values()],.05/16,True);memory[task]={'correct':sum(index[name,r['id']]['correct'] for r in source),'full_correct':sum(r['correct'] for r in source),'rows':len(source),'delta_accuracy':effect,'noninferior':effect['ci'][0]>=-.05};qualified &= effect['ci'][0]>=-.05
  result[name]={'nll':float(np.mean([index[name,r['id']]['nll'] for r in wiki])),'delta_nll_full':nll,'memory':memory,'joint_usability_pass':bool(qualified)}
 return result

def history(directory):
 p=ROOT/directory
 if not (p/'seal.json').exists():return {'status':'NOT_RUN'}
 rr=json.loads((p/'rows.json').read_text());gg=json.loads((p/'gates.json').read_text());lock=json.loads((ROOT/'research/phase3h/CONFIRMATION_LOCK.json').read_text());allowed={tuple(x) for x in lock['history_confirmed_cells']};complete={};cells=[];contrasts=[]
 for task in ('color','digit','direction'):
  for place in ('prefix','gap','both'):
   key=task+'/'+place;requested={r['family_id'] for r in rows(CFG['data']+'/memory-history-confirmation.jsonl') if r['task']==task and r['placement']==place};accepted=[]
   for fam in requested:
    subset=[r for r in rr if r['task']==task and r['placement']==place and r['family_id']==fam];have={(r['variant'],r['query'],r['strategy']) for r in subset};need={(v,q,s) for v in (0,1) for q in ('after','during') for s in ('zero_natural','decay_dormant','local_exact','full_gap_recompute')}
    if need<=have:accepted.append(fam)
   status='BLOCKED_PILOT' if (task,place) not in allowed else 'BLOCKED' if len(accepted)<.75*len(requested) else 'CONDITIONAL_ON_NUMERIC_ACCEPTANCE' if len(accepted)<len(requested) else 'PASS';complete[key]={'requested':len(requested),'accepted':len(accepted),'status':status};source=[r for r in rr if r['task']==task and r['placement']==place and r['family_id'] in accepted];idx={(r['family_id'],r['variant'],r['query'],r['strategy']):r for r in source}
   for when in ('after','during'):
    for strategy in sorted({r['strategy'] for r in source}):
     sub=[r for r in source if r['query']==when and r['strategy']==strategy];vals={};nll={};logits={}
     for r in sub:
      vals.setdefault(r['family_id'],[]).append(r['correct']-r['full']['correct']);nll.setdefault(r['family_id'],[]).append(r['answer_nll']-r['full']['answer_nll']);logits.setdefault(r['family_id'],[]).append(r['logit_contrast']-r['full']['logit_contrast'])
     if sub:cells.append({'task':task,'placement':place,'query':when,'strategy':strategy,'correct':sum(r['correct'] for r in sub),'full_correct':sum(r['full']['correct'] for r in sub),'rows':len(sub),'families':len(vals),'status':status,'delta_accuracy':boot([np.mean(v) for v in vals.values()],.05/126),'delta_answer_nll':boot([np.mean(v) for v in nll.values()],.05/126),'delta_logit_contrast':boot([np.mean(v) for v in logits.values()],.05/126)})
   for label,aa,bb in [('prefix_drop','zero_natural','decay_dormant'),('gap_writes','decay_dormant','local_exact')]:
    vals=[np.mean([idx[f,v,'after',aa]['correct']-idx[f,v,'after',bb]['correct'] for v in (0,1)]) for f in accepted];contrasts.append({'task':task,'placement':place,'contrast':label,'status':status,'effect':boot(vals,.05/18) if vals else None})
 return {'completeness':complete,'gate_counts':dict(collections.Counter(str((g['task'],g['kind'],g['pass'])) for g in gg)),'cells':cells,'contrasts':contrasts,'scope':'Family completeness per predeclared task/write-location primary cell. Different placements are not pooled or treated as independent families.'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();extras=['research/phase3h/CONFIRMATION_LOCK.json']
 for name in ('confirmation-static-v1','confirmation-dynamic130-v1','confirmation-dynamic370-v1','confirmation-history-v1'):
  if (ROOT/'results/phase3h'/name/'seal.json').exists():extras.append('results/phase3h/'+name+'/seal.json')
 for seal_path in extras:
  if seal_path.endswith('/seal.json'):
   folder=(ROOT/seal_path).parent
   for name,m in json.loads((ROOT/seal_path).read_text())['files'].items():assert sha(folder/name)==m['sha256'],str(folder/name)
 cfg,out=init(a.output,extras,cuda=False,spec={'models_analyzed':['mamba2-130m','mamba2-370m'],'scope':'CPU-only aggregation; config.model is the inherited tokenizer/calibration contract, no model is loaded; completed inputs bound by their seals.'});data={'static':static('results/phase3h/confirmation-static-v1'),'dynamic':{m:dynamic('results/phase3h/confirmation-dynamic'+n+'-v1',m) for m,n in [('mamba2-130m','130'),('mamba2-370m','370')]},'history':history('results/phase3h/confirmation-history-v1')};write(out/'analysis.json',data);finish(out,{'status':'PASS','scope':'CPU statistics from sealed records only; numerical failures remain failures; missing branches NOT_RUN; no adaptive stopping/threshold changes.'})
if __name__=='__main__':main()
