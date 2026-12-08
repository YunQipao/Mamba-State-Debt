"""Bounded new-template functional controls; all native rejects retained."""
import argparse,re,time
from icommon import *
from iruntime import *
from history import answer
from selection import resident
from mamba_ssm.utils.generation import InferenceParams
from transformers import AutoTokenizer
def measured(fn):
 torch.cuda.synchronize();t=time.perf_counter();v=fn();torch.cuda.synchronize();return v,time.perf_counter()-t
def parse_category(tok,ids,labels):
 text=tok.decode(ids);m=re.match(r'^\s*([A-Za-z]+|\d+)(?=\s|[.,;:!?]|$)',text)
 found=m.group(1).casefold() if m else None;return {'text':text,'parsed_category':found,'valid_category':found in [x.casefold() for x in labels]}
def second_question_gate(tok,r):
 text=tok.decode(r['tokens']);q=tok.decode(r['second_query']);key=next((k for k in r['key_strings'] if k in q),None);assert key is not None
 pattern=(r'The parcel marked '+re.escape(key)+r' was shipped to ([A-Za-z]+)\.') if r['task']=='shipping' else r'The registered (?:color|code) for '+re.escape(key)+r' is ([A-Za-z0-9]+)\.'
 matches=re.findall(pattern,text);assert len(matches)==1 and matches[0]==r['second_target_text'];assert tok.encode(' '+matches[0],add_special_tokens=False)==[r['second_target_token']]
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['memory','generation'],required=True);p.add_argument('--role',choices=['discovery','confirmation'],default='confirmation');p.add_argument('--output',required=True);a=p.parse_args();lock=json.loads((ROOT/'research/phase3i/FUNCTIONAL_LOCK.json').read_text());data=CFG['data']+('/memory-'+a.role+'.jsonl' if a.mode=='memory' else '/memory-generation.jsonl');cfg,out=init(a.output,[data,'research/phase3i/FUNCTIONAL_LOCK.json','results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json'],spec=vars(a));tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);cases={c['id']:c for c in json.loads((ROOT/'research/phase3i/candidates.json').read_text())};master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);records=[];gates=[];ability=[];guard=Guard();contracts={}
 source=rows(data)
 if a.mode=='generation':
  for r in source:second_question_gate(tok,r)
 for r in source:
  guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];start,end=r['prefix_end'],r['query_start'];native=InferenceParams(4096,1);truth=master(ids,inference_params=native).logits;fm=answer(truth,r);ability.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'placement':r['placement'],**fm});write(out/'full-ability.json',ability);prefix=StateSession(full);prefix.feed(model,ids[:,:start]);fend,clone_seconds=measured(prefix.branch);_,full_gap_seconds=measured(lambda:fend.feed(model,ids[:,start:end]));fp=fend.branch();fy=fp.feed(model,ids[:,end:]);nf=StateSession(full);nf.params.key_value_memory_dict=native.key_value_memory_dict;cc=[compare(fy,truth[:,end:],TOL),*check_pairs(fp,nf)];gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'kind':'native_full_noop','pass':all(x['pass'] for x in cc),'checks':cc});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  if a.mode=='generation':second_question_gate(tok,r)
  for name in lock['cases']:
   tiers=make_case(model,cases[name]);ac=transform(prefix,tiers);contracts[name]={'cache_shapes':[[list(t.shape) for t in p] for p in ac.cache.values()],'active_cache_bytes':cache_bytes(ac),'model_plus_used_tiers_unique_bytes':resident(model,tiers),'full_query_cache_bytes':cache_bytes(prefix),'scope':'Diagnostic model+used tiers only; process also holds Native/Oracle copies. No latency or deployment-memory claim.'};write(out/'case-contracts.json',contracts);ac.trace={};ac.feed(model,ids[:,start:end])
   if a.mode=='generation':
    y=ac.feed(model,ids[:,end:]);first=[]
    for k in range(lock['generated_tokens_per_answer']):
     token=int(y[0,-1].argmax());first.append(token);y=ac.feed(model,torch.tensor([[token]],device='cuda'))
   trace=ac.trace;ac.trace=None;local,local_seconds=measured(lambda:local_replay(model,prefix,trace,full));lift=transform(ac,full);cc=[]
   for i,t in enumerate(tiers):
    expected=local.cache[i][1]
    if t.nheads!=t.original_nheads:expected=expected[:,t.head_ids]
    if t.q is not None:expected=expected@t.q
    cc.extend([compare(ac.cache[i][1],expected,TOL),compare(lift.cache[i][0],local.cache[i][0],TOL)])
   gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'case':name,'kind':'same_local_input','pass':all(x['pass'] for x in cc),'checks':cc});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   info={'id':r['id'],'family_id':r['family_id'],'variant':r['variant'],'task':r['task'],'placement':r['placement'],'case':name,'active_cache_bytes':cache_bytes(ac),'full_query_cache_bytes':cache_bytes(prefix),'checkpoint_bytes':cache_bytes(prefix),'local_input_bytes':sum(h.numel()*h.element_size() for v in trace.values() for h in v),'token_log_bytes':(ids[:,start:end].numel()+(len(first)+ids[:,end:].numel() if a.mode=='generation' else 0))*8,'checkpoint_clone_seconds':clone_seconds,'full_gap_scan_seconds':full_gap_seconds,'local_replay_seconds':local_seconds,'cost_scope':'Actual diagnostic operations, with Full references/traces/model copies. Subroutine seconds are not E2E serving costs; method needs are stated separately. Dormant/Checkpoint/logs are extra; no free memory claim.'}
   if a.mode=='memory':
    freeze=lift.branch();decay=lift.branch();dormant_bytes=0;checks=[];dormant_buffers=[]
    for i,t in enumerate(tiers):
     p0=prefix.cache[i][1]
     if t.q is not None:missing=p0-(p0@t.q)@t.q.T
     elif t.nheads!=t.original_nheads:
      missing=p0.clone();missing[:,t.head_ids]=0
     else:missing=torch.zeros_like(p0)
     # Full-shaped dormant diagnostic buffer is actually allocated and charged, not just its nonzeros.
     dormant_buffers.append(missing);dormant_bytes+=missing.numel()*missing.element_size();hidden=torch.cat(trace[i],1);_,_,_,_,_,factor,_=local_signals(full[i],hidden,prefix.cache[i]);freeze.cache[i][1].add_(missing);decay.cache[i][1].add_(missing*factor.float()[:,:,None,None]);expected=lift.cache[i][1].double()+missing.double()*factor[:,:,None,None];checks.append(compare(decay.cache[i][1],expected,TOL))
    gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'case':name,'kind':'decay_fp64_reference','pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
    if not gates[-1]['pass']:continue
    decomposition=[]
    for i in range(len(full)):
     z,d,l,f=[s.cache[i][1].double() for s in (lift,decay,local,fend)];den=f.norm().clamp_min(1e-30);prefix_missing=d-z;writes_missing=l-d;trajectory=l-f;local_missing=l-z
     decomposition.append({'layer':i,'prefix_complement_l2':float(prefix_missing.norm()/den),'missing_gap_write_l2':float(writes_missing.norm()/den),'local_missing_l2':float(local_missing.norm()/den),'cross_layer_trajectory_l2':float(trajectory.norm()/den),'prefix_write_cross_term':float(2*(prefix_missing*writes_missing).sum()/den.square()),'local_trajectory_cross_term':float(-2*(local_missing*trajectory).sum()/den.square()),'identity_residual':float((local_missing-prefix_missing-writes_missing).norm()/den)})
    info['state_decomposition']=decomposition
    for method,state in [('zero_natural',lift),('freeze_dormant',freeze),('decay_dormant',decay),('local_exact',local),('full_gap_recompute',fend)]:
     b=state.branch();y=b.feed(model,ids[:,end:]);records.append({**info,'query':'after','strategy':method,'full':fm,**answer(y,r),'dormant_buffer_bytes':dormant_bytes if 'dormant' in method else 0})
    during=ac.branch();y=during.feed(model,ids[:,end:]);records.append({**info,'query':'during','strategy':'actual_reduced','full':fm,**answer(y,r),'dormant_buffer_bytes':0})
   else:
    hist=ids[:,start:].tolist()[0]+first;recompute=prefix.branch();_,recompute_seconds=measured(lambda:recompute.feed(model,torch.tensor([hist],device='cuda')));full_own=prefix.branch();y=full_own.feed(model,ids[:,start:]);own_first=[]
    for k in range(lock['generated_tokens_per_answer']):
     token=int(y[0,-1].argmax());own_first.append(token);y=full_own.feed(model,torch.tensor([[token]],device='cuda'))
    second_ids=torch.tensor([r['second_query']],device='cuda');ng=InferenceParams(4096,1);native_actual=master(torch.cat((ids[:,:start],torch.tensor([hist],device='cuda'),second_ids),1),inference_params=ng).logits[:,-second_ids.shape[1]:];rg=recompute.branch();yr=rg.feed(model,second_ids);gn=StateSession(full);gn.params.key_value_memory_dict=ng.key_value_memory_dict;cc=[compare(yr,native_actual,TOL),*check_pairs(rg,gn)];gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'case':name,'kind':'generated_actual_history_native_noop','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates)
    if not gates[-1]['pass']:continue
    for method,state,f in [('zero_natural',lift,first),('local_exact',local,first),('full_gap_actual_history',recompute,first),('always_full_own_history',full_own,own_first)]:
     b=state.branch();y=b.feed(model,torch.tensor([r['second_query']],device='cuda'));logits=answer(y,{**r,'target_token':r['second_target_token'],'counterfactual_token':r['target_token']});second=[]
     for k in range(lock['generated_tokens_per_answer']):
      token=int(y[0,-1].argmax());second.append(token);y=b.feed(model,torch.tensor([[token]],device='cuda'))
     p1=parse_category(tok,f,r['label_texts']);p2=parse_category(tok,second,r['label_texts']);c1=p1['parsed_category']==r['target_text'].casefold();c2=p2['parsed_category']==r['second_target_text'].casefold();records.append({**info,'strategy':method,'first_answer':p1,'second_answer':p2,'first_correct':int(c1),'second_correct':int(c2),'joint_correct':int(c1 and c2),'second_answer_teacher_forced_metrics':logits,'first_tokens':f,'second_tokens':second,'actual_history_recompute_seconds':recompute_seconds,'same_actual_history':method!='always_full_own_history'})
   write(out/'rows.json',records);del trace,local,lift,ac,tiers;gc.collect()
  print(r['id'],len(records),flush=True);torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','mode':a.mode,'rows':len(records),'inputs':len(ability),'scope':'All Native rejects retained, no task/template replacements. Full capability is unfiltered. Frozen cases selected before functional outcomes; structured generation is not general semantic quality.'})
if __name__=='__main__':main()
