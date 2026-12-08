"""Fixed-input source/feature gates and complete candidate records; no matching by future."""
import argparse
from icommon import *
from iruntime import *
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',required=True);p.add_argument('--model',default='mamba2-130m');p.add_argument('--limit',type=int);p.add_argument('--lock');p.add_argument('--feature-reference',action='store_true');a=p.parse_args();data=CFG['data']+'/language-'+a.role+'.jsonl';extra=[data,'research/phase3i/candidates.json','results/phase3i/data-audit-v1/seal.json','results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json']
 if a.model=='mamba2-370m':extra+=['results/phase3h/basis-370-v1/bases.pt']
 if a.lock:extra+=[a.lock]
 cfg,out=init(a.output,extra,model=a.model,spec=vars(a));cases=json.loads((ROOT/'research/phase3i/candidates.json').read_text())
 if a.lock:cases=json.loads((ROOT/a.lock).read_text())['cases']
 source=rows(data);source=source[:a.limit] if a.limit else source;master=load_model(a.model).requires_grad_(False);model=attach_state(master);full=make_tiers(model);records=[];gates=[];states=[];guard=Guard()
 for ri,r in enumerate(source):
  guard.check();ids=torch.tensor(r['tokens'][:385],device='cuda')[None];nc=InferenceParams(4096,1);native=master(ids[:,:384],inference_params=nc).logits;prefix=StateSession(full);prefix.feed(model,ids[:,:128]);fend=prefix.branch();fend.trace={};fgy=fend.feed(model,ids[:,128:256]);fulltrace=fend.trace;fend.trace=None;fpost=fend.branch();fy=fpost.feed(model,ids[:,256:384]);nref=StateSession(full);nref.params.key_value_memory_dict=nc.key_value_memory_dict;cc=[compare(fy,native[:,256:],TOL),*check_pairs(fpost,nref)];gates.append({'id':r['id'],'kind':'native_full_noop','pass':all(x['pass'] for x in cc),'checks':cc});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  for case in cases:
   guard.check();tiers=make_case(model,case,a.model);ac=transform(prefix,tiers);ac.trace={};gy=ac.feed(model,ids[:,128:256]);trace=ac.trace;ac.trace=None;local=local_replay(model,prefix,trace,full);lift=transform(ac,full);cc=[]
   for i,t in enumerate(tiers):
    expected=local.cache[i][1]
    if t.nheads!=t.original_nheads:expected=expected[:,t.head_ids]
    if t.q is not None:expected=expected@t.q
    cc.extend([compare(ac.cache[i][1],expected,TOL),compare(lift.cache[i][0],local.cache[i][0],TOL)])
   gates.append({'id':r['id'],'case':case['id'],'kind':'same_local_input','pass':all(x['pass'] for x in cc),'checks':cc});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   feat,layer,refs=metrics(lift,local,fend,prefix,trace,fulltrace,full,case,a.model,check_reference=a.feature_reference and ri==0);feature_pass=max(x['squared_identity_residual'] for x in layer)<1e-10 and max(x['decay_write_identity'] for x in layer)<1e-10 and all(x['check']['pass'] for x in refs);gates.append({'id':r['id'],'case':case['id'],'kind':'feature_arithmetic','pass':feature_pass,'fp64_local_references':refs});write(out/'gates.json',gates)
   gap=losses(gy[:,:127],ids[0,129:256],fgy[:,:127])['128'];gap['kl_full_candidate']=losses(gy,ids[0,129:257],fgy)['128']['kl_full_candidate'];entropy=float(-(gy.float().log_softmax(-1).exp()*gy.float().log_softmax(-1)).sum(-1).mean());feat['compression_fraction']=1-sum(pair[1].numel() for pair in ac.cache.values())/sum(pair[1].numel() for pair in fend.cache.values());feat['active_state_energy']=sum(float(pair[1].double().square().mean()) for pair in ac.cache.values())/len(ac.cache)
   feat.update(gap_nll=gap['nll'],gap_delta_nll=gap['delta_nll'],gap_kl=gap['kl_full_candidate'],gap_entropy=entropy);states.append({'id':r['id'],'case':case['id'],'feature_gate_pass':feature_pass,'layers':layer});write(out/'state-errors.json',states)
   for strategy,state in [('zero_natural',lift),('local_exact',local)]:
    branch=state.branch();y=branch.feed(model,ids[:,256:384]);records.append({'id':r['id'],'case':case['id'],'strategy':strategy,'windows':losses(y,ids[0,257:385],fy),'gap_quality':gap,'internal_gap_predictions':127,'features':feat,'feature_gate_pass':feature_pass,'active_cache_bytes':cache_bytes(ac),'checkpoint_bytes':cache_bytes(prefix) if strategy=='local_exact' else 0,'local_input_bytes':sum(v.numel()*v.element_size() for c in trace.values() for v in c) if strategy=='local_exact' else 0,'model':a.model});write(out/'rows.json',records)
   del ac,local,lift,trace,tiers;gc.collect()
  print(r['id'],len(records),flush=True);torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','documents_requested':len(source),'cases':[r['id'] for r in cases],'rows':len(records),'feature_reference':a.feature_reference,'scope':'No output-based replacement. Feature failures do not relabel valid prediction gates. All Full/Local information and activation logs are Oracle diagnostics, not serving costs or deployable risk features.'})
if __name__=='__main__':main()
