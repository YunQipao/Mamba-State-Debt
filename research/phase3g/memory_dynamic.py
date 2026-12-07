"""Temporary rank reduction while writing facts; query only after full-rank return."""
import argparse,gc
from common import *
from state_runtime import *
from selection import calibration
from dynamic import plans,measured,partial_replay
from gate import compare

def answer(y,r):
 v=y[0,-1].float();p=v.log_softmax(-1);a,b=r['target_token'],r['counterfactual_token'];return {'correct':int(int(v.argmax())==a),'answer_nll':float(-p[a]),'answer_probability':float(p[a].exp()),'logit_contrast':float(v[a]-v[b])}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],default='discovery');a=p.parse_args();data='results/phase3g/data-v2/memory-'+a.role+'.jsonl';extra=[data,'results/phase3g/calibration-v1/bases.pt','results/phase3g/ghost2-calibration-v1/mappings.json','results/phase3g/validation-v2/seal.json'];
 if a.role=='confirmation':extra+=['research/phase3g/CONFIRMATION_LOCK.json']
 cfg,out=init(a.output,extra,spec={'role':a.role,'scope':'Fixed actual facts/queries, Full prefix32 before facts, compressed facts+distractors, full query. Different gap lengths derive from facts, not falsely labelled fixed128.'});master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);bases=calibration();rr=[r for r in rows(data) if r['facts']==4 and r['delay']==128];families=sorted({r['family_id'] for r in rr});families=families[:4] if a.role=='discovery' else families;rr=[r for r in rr if r['family_id'] in families];records=[];gates=[];guard=Guard();cases=['bass96-all','coordinate96-all','head-joint18']
 if a.role=='confirmation':
  lock=json.loads((ROOT/'research/phase3g/CONFIRMATION_LOCK.json').read_text());assert len(families)==lock['memory_families_per_task'];assert set(r['task'] for r in rr)==set(lock['memory_tasks']);rr=[r for r in rr if r['task'] in lock['dynamic_memory_tasks']]
 for r in rr:
  guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];start,end=r['facts_start'],r['query_start'];truth=master(ids).logits[:,-1:];prefix=StateSession(full);prefix.feed(model,ids[:,:start]);fend=prefix.branch();fend.feed(model,ids[:,start:end]);post=ids[:,end:];f=fend.branch();fy=f.feed(model,post);control=compare(fy[:,-1:],truth,TOL);gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'variant':r['variant'],'pass':control['pass'],'kind':'native_full_noop','checks':[control]});write(out/'gates.json',gates)
  if not control['pass']:continue
  fm=answer(truth,r)
  for name in cases:
   tiers,_=plans(model,full,bases,name);actual=transform(prefix,tiers);actual.trace={};actual.feed(model,ids[:,start:end]);trace=actual.trace;actual.trace=None;local=local_replay(model,prefix,trace,full);aa=transform(actual,full);checks=[]
   for i,tier in enumerate(tiers):
    e=local.cache[i][1]
    if tier.nheads!=tier.original_nheads:e=e[:,tier.head_ids]
    if tier.q is not None:e=e@tier.q
    checks.append(compare(actual.cache[i][1],e,TOL))
   ok=all(c['pass'] for c in checks);gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'case':name,'pass':ok,'kind':'fixed_local_projection','checks':checks});write(out/'gates.json',gates)
   if not ok:continue
   pbuf={i:[torch.cat(chunks,1)[:,-35:].clone()] for i,chunks in trace.items()};partial=partial_replay(pbuf,full,actual.offset)
   for strategy,state in [('zero_natural',aa),('local_exact',local),('partial32_zero_start',partial),('full_gap_recompute',fend)]:
    s=state.branch();y=s.feed(model,post);records.append({'id':r['id'],'family_id':r['family_id'],'variant':r['variant'],'task':r['task'],'case':name,'strategy':strategy,'gap_tokens':end-start,'facts':4,'inserted_delay':128,'full':fm,**answer(y[:,-1:],r)});write(out/'rows.json',records)
   del actual,local,aa,trace;gc.collect();torch.cuda.empty_cache()
  print(r['id'],len(records),flush=True)
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTIONS' if any(not g['pass'] for g in gates) else 'PASS','role':a.role,'families':len(families),'cases':cases,'rows':len(records),'scope':'Paired-family analysis must retain both variants/all compared cases; numeric-rejected inputs are not replaced. Full recompute requires checkpoint+tokens, local requires recorded actual layer inputs, no repair of earlier emitted tokens.'});seal(out)
if __name__=='__main__':main()
