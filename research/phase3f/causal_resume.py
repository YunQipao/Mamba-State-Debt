"""Clean/corrupted functional role diagnostics. Every donor is an offline Oracle."""
import argparse,gc
from common import *
from phase3b0_block import attach,feed_block
from phase3a_dynamic import Session,make_plan
from mamba_ssm.utils.generation import InferenceParams
from gate import compare

def metric(y,target,other):
 z=y.float().log_softmax(-1);return {'answer_probability':float(z[target].exp()),'answer_nll':float(-z[target]),'logit_contrast':float(z[target]-z[other]),'correct':int(int(z.argmax())==target)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1';scores='results/phase3e/importance-v1/scores.json';cfg,out=init(a.output,[data+'/memory-discovery.jsonl',data+'/language-calibration.jsonl',scores,'results/phase3f/causal-v1/rows.json','results/phase3f/causal-v1/checks.json','results/phase3f/causal-v1/provenance.json']);native=load_model().requires_grad_(False);m=copy.deepcopy(native);attach(m);plan=make_plan(m);guard=Guard();cal=rows(data+'/language-calibration.jsonl')[0];ids=torch.tensor(cal['tokens'][:257],device='cuda')[None];session=Session(4096,plan);session.feed(m,ids[:,:128]);s=session.branch();y=feed_block(m,s,ids[:,128:]);checks=[assert_close(y,native(ids).logits[0,128:],TOL)]
 # Compare all cache components against independent Native full prefill.
 native_cache=InferenceParams(4096,1);native(ids,inference_params=native_cache)
 checks += [assert_close(t,native_cache.key_value_memory_dict[i][j],TOL) for i,pair in s.cache.items() for j,t in enumerate(pair)]
 bad=session.branch();bad.cache[23][1].add_(1000);wrong=feed_block(m,bad,ids[:,128:]);assert not compare(wrong,y,TOL)['pass'],'Cache pollution negative control not detected'
 for i,pair in session.cache.items():
  for j,t in enumerate(pair):assert t.data_ptr()!=s.cache[i][j].data_ptr(),'Branch alias pollution'
 sc=json.loads((ROOT/scores).read_text());groups=[]
 for i in (0,12,23):
  lo=sorted(range(24),key=lambda h:sc['language'][i][h]);mo=sorted(range(24),key=lambda h:sc['memory'][i][h]);rank=sorted(range(24),key=lambda h:mo.index(h)-lo.index(h));groups += [(i,'query-high',rank[-2:]),(i,'language-high',rank[:2])]
 allrows=[r for r in rows(data+'/memory-discovery.jsonl') if r['delay_inserted_tokens']==128];families=sorted({r['family_id'] for r in allrows})[:8];pairs=[]
 for task in ('color','digit'):
  for fam in families:
   pair=sorted([r for r in allrows if r['family_id']==fam and r['task']==task],key=lambda r:r['id']);assert len(pair)==2;pairs.append(pair)
 records=[{**r,'source_run':'results/phase3f/causal-v1'} for r in json.loads((ROOT/'results/phase3f/causal-v1/rows.json').read_text())];checks += json.loads((ROOT/'results/phase3f/causal-v1/checks.json').read_text());completed={r['id'] for r in records};rejected=[];random_donor={}
 for clean,corrupt in pairs:
  if clean['id'] in completed:continue
  guard.check();ct=clean['tokens'];dt=corrupt['tokens'];assert len(ct)==len(dt) and clean['query_start']==corrupt['query_start'] and clean['facts_end']==corrupt['facts_end'];target=clean['target_token'];other=corrupt['target_token'];assert target!=other;ci=torch.tensor(ct,device='cuda')[None];di=torch.tensor(dt,device='cuda')[None];cy=native(ci).logits[0,-1];dy=native(di).logits[0,-1];base={'id':clean['id'],'family_id':clean['family_id'],'task':clean['task'],'clean':metric(cy,target,other),'corrupt':metric(dy,target,other)}
  prepared={};accept=True;prechecks=[]
  for boundary_name,boundary in [('facts',clean['facts_end']),('prequery',clean['query_start'])]:
   cleanstate=Session(4096,plan);cleanstate.feed(m,ci[:,:boundary]);badstate=Session(4096,plan);badstate.feed(m,di[:,:boundary]);suffix=di[:,boundary:];noresult=feed_block(m,badstate.branch(),suffix)[-1];positive_result=feed_block(m,cleanstate.branch(),suffix)[-1];nn=compare(noresult,dy,TOL);pp=compare(positive_result,cy,TOL);prechecks.append({'boundary':boundary_name,'no_op':nn,'all_state_positive':pp});accept=accept and nn['pass'] and pp['pass'];prepared[boundary_name]=(boundary,cleanstate,badstate,positive_result)
  if not accept:
   rejected.append({'id':clean['id'],'family_id':clean['family_id'],'task':clean['task'],'checks':prechecks,'reason':'Original unchanged numerical tolerance failed BEFORE intervention; retain failed input, no treatment effect accepted.'});write(out/'rejections.json',rejected);del prepared;gc.collect();torch.cuda.empty_cache();continue
  checks += prechecks
  for boundary_name,(boundary,cleanstate,badstate,positive_result) in prepared.items():
   suffix=di[:,boundary:];records.append({**base,'role':'positive-all-state','boundary':boundary_name,**metric(positive_result,target,other)})
   for layer,group,heads in groups:
    for component in ('ssm','conv','both'):
     branch=badstate.branch()
     if component in ('ssm','both'):branch.cache[layer][1][:,heads]=cleanstate.cache[layer][1][:,heads]
     if component in ('conv','both'):
      features=torch.tensor([h*64+j for h in heads for j in range(64)],device='cuda');branch.cache[layer][0].index_copy_(1,features,cleanstate.cache[layer][0].index_select(1,features))
     value=feed_block(m,branch,suffix)[-1];records.append({**base,'role':'storage','boundary':boundary_name,'layer':layer,'group':group,'heads':heads,'component':component,'replaced_ssm_values':len(heads)*64*128 if component in ('ssm','both') else 0,**metric(value,target,other)})
   key=(clean['task'],boundary_name)
   if key in random_donor:
    donor=random_donor[key];branch=badstate.branch();branch.cache[12][1][:,:2]=donor[1][:,:2];value=feed_block(m,branch,suffix)[-1];records.append({**base,'role':'other-family-state-control','boundary':boundary_name,'layer':12,'heads':[0,1],'component':'ssm',**metric(value,target,other)})
   random_donor[key]=tuple(t.clone() for t in cleanstate.cache[12]);del cleanstate,badstate,branch
  # Head readout at history vs current query; same2-head budget/strength.
  captured={};hooks=[]
  for i in (0,12,23):
   hooks.append(native.backbone.layers[i].mixer.out_proj.register_forward_pre_hook(lambda mod,args,i=i:captured.update({('head',i):args[0].detach().clone()})))
   hooks.append(native.backbone.layers[i].register_forward_hook(lambda mod,args,result,i=i:captured.update({('residual',i):tuple(x.detach().clone() for x in result)})))
  native(ci)
  for h in hooks:h.remove()
  for layer,group,heads in groups:
   for timing,pos in [('irrelevant',0),('facts',clean['facts_end']-1),('query',len(ct)-1)]:
    def patch(mod,args):
     x=args[0].clone();features=torch.tensor([h*64+j for h in heads for j in range(64)],device='cuda');x[:,pos,features]=captured[('head',layer)][:,pos,features];return (x,)
    handle=native.backbone.layers[layer].mixer.out_proj.register_forward_pre_hook(patch);value=native(di).logits[0,-1];handle.remove();records.append({**base,'role':'readout' if timing=='query' else 'transmission','boundary':timing,'layer':layer,'group':group,'heads':heads,'component':'postnorm-head','patched_values':128,**metric(value,target,other)})
  # Whole residual is separate larger-budget Oracle, not compared as equal2-head.
  for layer in (0,12,23):
   pos=clean['facts_end']-1
   def patch_res(mod,args,result):
    vals=[x.clone() for x in result]
    for j,x in enumerate(vals):x[:,pos]=captured[('residual',layer)][j][:,pos]
    return tuple(vals)
   handle=native.backbone.layers[layer].register_forward_hook(patch_res);value=native(di).logits[0,-1];handle.remove();records.append({**base,'role':'residual-oracle','boundary':'facts','layer':layer,'component':'hidden+residual',**metric(value,target,other)})
  write(out/'rows.json',records);write(out/'checks.json',checks);print(clean['task'],clean['family_id'],len(records),flush=True);gc.collect();torch.cuda.empty_cache()
 write(out/'rejections.json',rejected);write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTED_INPUTS' if rejected else 'PASS','requested_families_per_task':8,'rejections':rejected,'valid_pairs_by_task':{task:len({r['family_id'] for r in records if r['task']==task}) for task in ('color','digit')},'families_per_task':8,'tasks':['color','digit'],'rows':len(records),'scope':'Exploration only; clean/corrupt swapped facts, same corrupt token history after patch, full width. Storage vs output interventions have different dimensional budgets, never directly treated as same score. All clean data are diagnostic Oracle, no deployment score. Positive full-state/no-op/block-vs-Native strict gates.'});seal(out)
if __name__=='__main__':main()
