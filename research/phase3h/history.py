"""Prefix complement versus missing gap writes on matched actual token histories."""
import argparse
from hcommon import *
from h_runtime import *
from dynamic import partial_replay,measured
from mamba_ssm.utils.generation import InferenceParams

def answer(y,r):
 v=y[0,-1].float();p=v.log_softmax(-1);a,b=r['target_token'],r['counterfactual_token'];return {'correct':int(int(v.argmax())==a),'answer_nll':float(-p[a]),'logit_contrast':float(v[a]-v[b]),'answer_probability':float(p[a].exp())}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],required=True);p.add_argument('--decay-gate-only',action='store_true');p.add_argument('--data');a=p.parse_args();data=a.data or CFG['data']+'/memory-history-'+a.role+'.jsonl';extra=[data,'results/phase3g/calibration-v1/bases.pt']
 if a.role=='confirmation':extra+=['research/phase3h/CONFIRMATION_LOCK.json']
 cfg,out=init(a.output,extra,spec={'role':a.role,'input_file':data,'decay_gate_only':a.decay_gate_only,'rank':96,'strategy_scope':'Full D/projection/Conv/norm BASS96; preserve vs discard prefix complement and update vs skip gap writes.'});master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);reduced=plans(model,'bass96');basis=calibration()['q_dt'];comp=[q[:,96:].to('cuda') for q in basis];rr=rows(data);records=[];gates=[];guard=Guard()
 if a.role=='discovery':rr=[r for r in rr if int(r['family_id'].rsplit('/',1)[1])<4]
 else:
  lock=json.loads((ROOT/'research/phase3h/CONFIRMATION_LOCK.json').read_text());allowed={tuple(x) for x in lock['history_confirmed_cells']};rr=[r for r in rr if (r['task'],r['placement']) in allowed]
 if a.decay_gate_only:rr=[r for r in rr if r['family_id'].endswith('/0') and r['variant']==0]
 for r in rr:
  guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];start,end=r['prefix_end'],r['query_start'];prefix=StateSession(full);prefix.feed(model,ids[:,:start]);fend,checkpoint_clone_seconds=measured(prefix.branch);_,full_gap_scan_seconds=measured(lambda:fend.feed(model,ids[:,start:end]));fpost=fend.branch();fy=fpost.feed(model,ids[:,end:]);native=InferenceParams(4096,1);truth=master(ids,inference_params=native).logits[:,-1:];nref=StateSession(full);nref.params.key_value_memory_dict=native.key_value_memory_dict;checks=[compare(fy[:,-1:],truth,TOL),*check_pairs(fpost,nref)];gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'placement':r['placement'],'kind':'native_scan_noop','pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
  if not gates[-1]['pass']:
   # Diagnose segmentation itself: accepted Native prefill+token-step, no threshold adjustment.
   ni=InferenceParams(4096,1);master(ids[:,:start],inference_params=ni);ni.seqlen_offset=start
   for one in ids[:,start:].split(1,1):ny=master(one,inference_params=ni).logits;ni.seqlen_offset+=1
   nnref=StateSession(full);nnref.params.key_value_memory_dict=ni.key_value_memory_dict;cc=[compare(ny,truth,TOL),compare(fy[:,-1:],ny,TOL),*check_pairs(fpost,nnref)];gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'placement':r['placement'],'kind':'diagnostic_native_step_vs_scan','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates);continue
  ac=transform(prefix,reduced);ac.trace={};decays={};originals={}
  for i,t in enumerate(reduced):
   originals[i]=t._project
   def project(h,i=i,t=t,orig=originals[i]):
    z,raw,dt=orig(h);decays[i]=torch.exp(nn.functional.softplus(dt+t.dt_bias).double().sum(1)*t.A.double()).float();return z,raw,dt
   t._project=project
  try:ac.feed(model,ids[:,start:end])
  finally:
   for i,t in enumerate(reduced):t._project=originals[i]
  trace=ac.trace;ac.trace=None;local,local_replay_seconds=measured(lambda:local_replay(model,prefix,trace,full));checks=check_pairs(ac,local,reduced);gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'placement':r['placement'],'kind':'fixed_local_projection','pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  zero=transform(ac,full);freeze=zero.branch();decay=zero.branch();gaponly=zero.branch();stored=0
  for i in range(len(full)):
   q=comp[i];coef=prefix.cache[i][1]@q;stored+=coef.numel()*coef.element_size();freeze.cache[i][1].add_(coef@q.T);decay.cache[i][1].add_((coef*decays[i][:,:,None,None])@q.T)
   # Oracle retain all gap writes but discard only the decayed prefix complement.
   gaponly.cache[i][1].copy_(local.cache[i][1]-(coef*decays[i][:,:,None,None])@q.T)
  decay_checks=[]
  for i in range(len(full)):
   h=torch.cat(trace[i],1);dt=full[i]._project(h)[2].double();factor=torch.exp(nn.functional.softplus(dt+full[i].dt_bias.double()).sum(1)*full[i].A.double());coef=prefix.cache[i][1].double()@comp[i].double();expected=zero.cache[i][1].double()+((coef*factor[:,:,None,None])@comp[i].double().T);decay_checks.append(compare(decay.cache[i][1],expected,TOL))
  gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'placement':r['placement'],'kind':'dormant_decay_fp64_reference','pass':all(c['pass'] for c in decay_checks),'checks':decay_checks});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  if a.decay_gate_only:continue
  partial=partial_replay(trace,full,ac.offset,32)
  # Independent token-step shadow on exactly the recorded layer inputs.
  if a.role=='discovery' and int(r['family_id'].rsplit('/',1)[1])==0 and r['variant']==0 and r['placement']=='gap':
   shadow=prefix.branch()
   for i,t in enumerate(full):
    for one in torch.cat(trace[i],1).split(1,1):t.step(one,*shadow.cache[i])
   cc=check_pairs(shadow,local);gates.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'kind':'shadow_vs_exact_replay','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates)
  methods={'zero_natural':zero,'freeze_dormant':freeze,'decay_dormant':decay,'local_exact':local,'gap_writes_only_oracle':gaponly,'partial32_zero_start':partial,'full_gap_recompute':fend}
  for when in ('after','during'):
   for name,state in methods.items():
    s=state.branch()
    if when=='during':s=transform(s,reduced)
    y=s.feed(model,ids[:,end:]);records.append({'id':r['id'],'family_id':r['family_id'],'variant':r['variant'],'task':r['task'],'facts':r['facts'],'delay':r['delay'],'placement':r['placement'],'query':when,'strategy':name,'full':answer(truth,r),**answer(y,r),'active_cache_bytes':cache_bytes(ac),'dormant_bytes':stored if 'dormant' in name else 0,'checkpoint_bytes':cache_bytes(prefix) if name in ('local_exact','full_gap_recompute') else 0,'local_input_bytes':sum(t.numel()*t.element_size() for c in trace.values() for t in c) if name=='local_exact' else 0,'token_log_bytes':ids[:,start:end].numel()*ids.element_size() if name=='full_gap_recompute' else 0,'gap_tokens':end-start,'prefix_tokens':start,'diagnostic_checkpoint_clone_seconds':checkpoint_clone_seconds,'diagnostic_full_gap_scan_seconds':full_gap_scan_seconds,'diagnostic_local_replay_seconds':local_replay_seconds,'fixed_full_basis_bytes':sum(q.numel()*q.element_size() for q in basis),'cost_scope':'Subroutine diagnostics; trace/Oracle overhead excluded from no deployment benchmark because no such claim is made.'});
  write(out/'rows.json',records);print(r['id'],len(records),flush=True);del ac,trace,local,methods;gc.collect()
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(records),'role':a.role,'scope':'No rejected replacement. Query-during uses same actual tokens with reduced query execution. Gap-writes-only is a labelled Oracle derived from exact local state, not deployable. Full gap reference uses clean checkpoint+actual tokens.'})
if __name__=='__main__':main()
