"""All fixed path controls on independently generated memory families, no training."""
from hcommon import *
from h_runtime import *
from memory_dynamic import answer
from selection import resident
from mamba_ssm.utils.generation import InferenceParams

def main():
 data='results/phase3h/path-data-v1/memory.jsonl';cfg,out=init('results/phase3h/path-memory-v1',[data,'results/phase3h/path-audit-v1/seal.json','research/phase3h/PATH_MEMORY_PROTOCOL.md','results/phase3g/calibration-v1/bases.pt','results/phase3g/ghost2-calibration-v1/mappings.json','results/phase3e/mappings-v2/mappings.json'],spec={'scope':'Separate prospective memory extension after NLP confirmation; no allocation change.'});master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);cases=['head-joint','stateonly-joint','head-gradient','stateonly-gradient','bass96','coordinate96','full-noD'];records=[];gates=[];full_records=[];contracts={};guard=Guard()
 for r in rows(data):
  guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];start,end=r['prefix_end'],r['query_start'];native=InferenceParams(4096,1);truth=master(ids,inference_params=native).logits;full_records.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'variant':r['variant'],**answer(truth[:,-1:],r)});write(out/'full-ability.json',full_records);prefix=StateSession(full);prefix.feed(model,ids[:,:start]);fend=prefix.branch();fend.feed(model,ids[:,start:end]);fp=fend.branch();fy=fp.feed(model,ids[:,end:]);nf=StateSession(full);nf.params.key_value_memory_dict=native.key_value_memory_dict;checks=[compare(fy,truth[:,end:],TOL),*check_pairs(fp,nf)];gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'kind':'native_full_noop','pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  fm=answer(truth[:,-1:],r)
  for name in cases:
   tiers=plans(model,name);ac=transform(prefix,tiers)
   if name not in contracts:
    contracts[name]={'heads_per_layer':[t.nheads for t in tiers],'state_dims':[t.d_state for t in tiers],'bc_groups':[t.groups for t in tiers],'pre_rotation_bc_widths':[t.bc for t in tiers],'norm_widths':[getattr(t,'full_width',t.width) for t in tiers],'in_projection_shapes':[list(t.in_weight.shape) for t in tiers],'out_projection_shapes':[list(t.out_weight.shape) for t in tiers],'head_ids':[t.head_ids.cpu().tolist() for t in tiers],'D_kept_head_ids':([selectors(model,'gradient',18)[i] for i in range(24)] if name=='full-noD' else [t.head_ids.cpu().tolist() for t in tiers] if name.startswith('head-') else [list(range(24)) for t in tiers]),'conv_cache_shapes':[list(pair[0].shape) for pair in ac.cache.values()],'ssm_cache_shapes':[list(pair[1].shape) for pair in ac.cache.values()],'active_cache_bytes':cache_bytes(ac),'model_and_used_tier_unique_bytes':resident(model,tiers),'model_parameter_unique_bytes':unique_bytes(list(model.parameters())),'scope':'Model+used tier storage excludes separate diagnostic Full reference. Ordinary Head path retains Full Conv history and original Full base for switching plus its packed selected copies; not a static physical-delete-Conv model. D control zeros Gradient-unselected D only.'};write(out/'case-contracts.json',contracts)
   ac.trace={};gy=ac.feed(model,ids[:,start:end]);trace=ac.trace;ac.trace=None;local=local_replay(model,prefix,trace,full);lift=transform(ac,full);checks=[]
   for i,t in enumerate(tiers):
    expected=local.cache[i][1]
    if t.nheads!=t.original_nheads:expected=expected[:,t.head_ids]
    if t.q is not None:expected=expected@t.q
    checks.extend([compare(ac.cache[i][1],expected,TOL),compare(lift.cache[i][0],local.cache[i][0],TOL)])
   gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'case':name,'kind':'same_local_input','pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   labels=ids[0,start+1:end+1];gapce=float(nn.functional.cross_entropy(gy[0].float(),labels));fullce=float(nn.functional.cross_entropy(truth[0,start:end].float(),labels))
   for strategy,s in [('zero_natural',lift),('local_exact',local)]:
    b=s.branch();y=b.feed(model,ids[:,end:]);records.append({'id':r['id'],'family_id':r['family_id'],'variant':r['variant'],'task':r['task'],'case':name,'strategy':strategy,'full':fm,**answer(y[:,-1:],r),'gap_nll':gapce,'gap_full_nll':fullce,'gap_delta_nll':gapce-fullce,'active_cache_bytes':cache_bytes(ac),'checkpoint_bytes':cache_bytes(prefix) if strategy=='local_exact' else 0,'local_input_bytes':sum(x.numel()*x.element_size() for h in trace.values() for x in h) if strategy=='local_exact' else 0})
   del ac,trace,local,lift;gc.collect()
  write(out/'rows.json',records);print(r['id'],len(records),flush=True);torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(records),'cases':cases,'families':64,'scope':'F on actual tokens; same local traces independently replayed. Full competence and complete paired families/task required; rejected inputs never replaced; no new selector.'})
if __name__=='__main__':main()
