"""Independent fixed-token instantaneous-path / trajectory confirmation, no training."""
import argparse,gc
from hcommon import *
from h_runtime import *
from dynamic import losses
from mamba_ssm.utils.generation import InferenceParams

def decompose(a,l,f):
 result=[]
 for i in a.cache:
  r={'layer':i}
  for j,key in enumerate(('conv','ssm')):
   av,lv,fv=[s.cache[i][j].double().flatten() for s in (a,l,f)];u=av-lv;v=lv-fv;t=av-fv;den=fv.square().sum().clamp_min(1e-30);cross=2*torch.dot(u,v);r[key]={'local_relative_l2':float(u.norm()/den.sqrt()),'trajectory_relative_l2':float(v.norm()/den.sqrt()),'total_relative_l2':float(t.norm()/den.sqrt()),'cross_term_over_full_squared':float(cross/den),'cosine':float(torch.dot(u,v)/(u.norm()*v.norm()).clamp_min(1e-30)),'identity_residual':float((t.square().sum()-u.square().sum()-v.square().sum()-cross).abs()/den)}
  result.append(r)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],required=True);p.add_argument('--model',default='mamba2-130m');a=p.parse_args();data=CFG['data']+'/language-'+a.role+'.jsonl';extra=[data,'results/phase3g/calibration-v1/bases.pt','results/phase3g/ghost2-calibration-v1/mappings.json','results/phase3e/mappings-v2/mappings.json']
 if a.role=='confirmation':extra+=['research/phase3h/CONFIRMATION_LOCK.json']
 if a.model=='mamba2-370m':extra+=['results/phase3h/basis-370-v1/bases.pt','results/phase3h/validation-370-v1/seal.json']
 cfg,out=init(a.output,extra,spec={'role':a.role,'scope':'Independent fixed-token F/L/A; all local inputs diagnostic/oracle recording, not deployment timing'},model=a.model);master=load_model(a.model).requires_grad_(False);model=attach_state(master);full=make_tiers(model);cases=['head-joint','stateonly-joint','head-gradient','stateonly-gradient','bass96','coordinate96','full-noD','joint-selectedD','joint-selectednorm'] if a.model=='mamba2-130m' else ['head-gradient','stateonly-gradient','bass96','coordinate96','full-noD'];source=rows(data);source=source[:4] if a.role=='discovery' else source[:80 if a.model=='mamba2-130m' else 40];guard=Guard();records=[];gates=[];states=[]
 if a.role=='confirmation':
  lock=json.loads((ROOT/'research/phase3h/CONFIRMATION_LOCK.json').read_text());assert cases==lock['dynamic_cases'][a.model]
 for r in source:
  guard.check();ids=torch.tensor(r['tokens'][:385],device='cuda')[None];n=128;end=256;post=ids[:,end:end+128];nc=InferenceParams(4096,1);truth=master(ids[:,:384],inference_params=nc).logits;prefix=StateSession(full);prefix.feed(model,ids[:,:n]);fend=prefix.branch();fend.feed(model,ids[:,n:end]);fpost=fend.branch();fy=fpost.feed(model,post);nref=StateSession(full);nref.params.key_value_memory_dict=nc.key_value_memory_dict;checks=[compare(fy,truth[:,end:],TOL),*check_pairs(fpost,nref)];gates.append({'id':r['id'],'kind':'native_full_noop','pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  for name in cases:
   guard.check();tiers=plans(model,name,a.model);ac=transform(prefix,tiers);ac.trace={};gy=ac.feed(model,ids[:,n:end]);trace=ac.trace;ac.trace=None;local=local_replay(model,prefix,trace,full);lift=transform(ac,full);checks=check_pairs(ac,local,tiers) if not name.startswith('head-') else []
   if name.startswith('head-'):
    for i,t in enumerate(tiers):checks.extend([compare(ac.cache[i][1],local.cache[i][1][:,t.head_ids],TOL),compare(lift.cache[i][0],local.cache[i][0],TOL)])
   ok=all(c['pass'] for c in checks);gates.append({'id':r['id'],'kind':'same_local_input','case':name,'pass':ok,'checks':checks});write(out/'gates.json',gates)
   if not ok:continue
   states.append({'id':r['id'],'case':name,'layers':decompose(lift,local,fend)});write(out/'state-errors.json',states)
   gapq=losses(gy,ids[0,n+1:end+1],truth[:,n:end])['128']
   for strategy,s in [('zero_natural',lift),('local_exact',local)]:
    branch=s.branch();y=branch.feed(model,post);records.append({'id':r['id'],'case':name,'strategy':strategy,'windows':losses(y,ids[0,end+1:end+129],fy),'gap_quality':gapq,'active_cache_bytes':cache_bytes(ac),'checkpoint_bytes':cache_bytes(prefix) if strategy=='local_exact' else 0,'local_input_bytes':sum(t.numel()*t.element_size() for chunks in trace.values() for t in chunks) if strategy=='local_exact' else 0});write(out/'rows.json',records)
   del ac,local,lift,trace,tiers;gc.collect()
  print(r['id'],len(records),flush=True);torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','model':a.model,'documents':len(source),'cases':cases,'rows':len(records),'scope':'Original tolerance. L uses fixed actual inputs; zero also loses prefix complement. Full-state noD changes downstream trajectory but not local capacity. Not a new algorithm.'})
if __name__=='__main__':main()
