"""All-head state-subspace causal probe; same-rank true/random directions, offline Oracles."""
import argparse,gc,hashlib
from common import *
from state_runtime import *
from selection import calibration
from gate import compare
from memory_dynamic import answer

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/memory-discovery.jsonl';cfg,out=init(a.output,[data,'results/phase3g/calibration-v1/bases.pt','results/phase3g/validation-v2/seal.json']);master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);base=calibration();source=[r for r in rows(data) if r['facts']==4 and r['delay']==128];families=sorted({r['family_id'] for r in source})[:4];records=[];gates=[];guard=Guard()
 for task in ('color','digit','direction'):
  for fam in families:
   pair=sorted([r for r in source if r['task']==task and r['family_id']==fam],key=lambda r:r['variant']);clean,bad=pair;ci=torch.tensor(clean['tokens'],device='cuda')[None];bi=torch.tensor(bad['tokens'],device='cuda')[None];target=clean['target_token'];other=bad['target_token'];bc={**clean,'counterfactual_token':other};cy=master(ci).logits[:,-1:];by=master(bi).logits[:,-1:];baseline=answer(by,bc);reference=answer(cy,bc);seed=int(hashlib.sha256(clean['id'].encode()).hexdigest()[:8],16);gen=torch.Generator(device='cuda').manual_seed(seed);cleanend=StateSession(full);cleanend.feed(model,ci)
   for site,boundary in [('write',clean['value_position']+1),('transmit',clean['facts_end']),('prequery',clean['query_start']),('readout',len(clean['tokens'])-1)]:
    guard.check();cs=StateSession(full);bs=StateSession(full);cs.feed(model,ci[:,:boundary]);bs.feed(model,bi[:,:boundary]);suffix=bi[:,boundary:];noop=bs.branch();ny=noop.feed(model,suffix)[:,-1:];positive=cs.branch();py=positive.feed(model,suffix)[:,-1:];hybrid=torch.cat((ci[:,:boundary],suffix),1);hy=master(hybrid).logits[:,-1:];checks=[compare(ny,by,TOL),compare(py,hy,TOL)];valid=all(c['pass'] for c in checks);gates.append({'family_id':fam,'task':task,'site':site,'pass':valid,'checks':checks,'positive_scope':'Clean prefix + actual corrupted suffix, not falsely the entire clean trajectory when future partner fact differs'});write(out/'gates.json',gates)
    if not valid:continue
    for layer in (0,12,23):
     q=base['q_dt'][layer].to('cuda');energy=int(base['state_energy'][layer].argmax());eye=torch.eye(128,device='cuda');subspaces=[('balanced1',q[:,:1]),('coordinate-energy1',eye[:,energy:energy+1]),('balanced32',q[:,:32]),('balanced96',q[:,:96])]
     for space,v in subspaces:
      for kind in ('clean','random-norm'):
       branch=bs.branch();coeff=(cs.cache[layer][1]-bs.cache[layer][1])@v
       if kind=='random-norm':noise=torch.randn(coeff.shape,device='cuda',generator=gen);coeff=noise*(coeff.norm()/noise.norm().clamp_min(1e-30))
       if site!='readout':
        norm=float(coeff.norm());branch.cache[layer][1].add_(coeff@v.T);y=branch.feed(model,suffix)[:,-1:]
       else:
        tier=full[layer];oldsplit,oldread=tier._split_conv,tier._readout;box={}
        def split(values):
         x,b,c=oldsplit(values);box['c']=c;return x,b,c
        def read(y,z):
         d=(cleanend.cache[layer][1]-branch.cache[layer][1])@v
         if kind=='random-norm':
          noise=torch.randn(d.shape,device='cuda',generator=gen);d=noise*(d.norm()/noise.norm().clamp_min(1e-30))
         box['norm']=float(d.norm());add=(d*(box['c']@v)[:,0,None,None,:]).sum(-1).flatten(-2);return oldread(y+add,z)
        tier._split_conv,tier._readout=split,read
        try:y=branch.feed(model,suffix)[:,-1:]
        finally:tier._split_conv,tier._readout=oldsplit,oldread
        norm=box['norm']
       metric=answer(y,bc);records.append({'family_id':fam,'task':task,'site':site,'layer':layer,'subspace':space,'rank':v.shape[1],'kind':kind,'applied_coefficient_fro_norm':norm,'state_values':int(coeff.numel()),'baseline':baseline,'clean_reference':reference,**metric});write(out/'rows.json',records)
     # Conv is a separate object/budget, not ranked against state entries.
     branch=bs.branch();branch.cache[layer][0].copy_(cs.cache[layer][0]);y=branch.feed(model,suffix)[:,-1:];records.append({'family_id':fam,'task':task,'site':site,'layer':layer,'subspace':'conv-oracle','rank':None,'kind':'clean','state_values':branch.cache[layer][0].numel(),'baseline':baseline,'clean_reference':reference,**answer(y,bc)})
   # Single actual-value-position transmission Oracle, two-stream block output.
   for layer in (0,12,23):
    captured={};handle=master.backbone.layers[layer].register_forward_hook(lambda m,args,result:captured.update({'hidden':result[0].detach().clone(),'residual':result[1].detach().clone()}));master(ci);handle.remove();pos=clean['value_position']
    def hook(m,args,result):
     h,res=result;h=h.clone();res=res.clone();h[:,pos]=captured['hidden'][:,pos];res[:,pos]=captured['residual'][:,pos];return h,res
    handle=master.backbone.layers[layer].register_forward_hook(hook)
    try:y=master(bi).logits[:,-1:]
    finally:handle.remove()
    records.append({'family_id':fam,'task':task,'site':'actual_value_token','layer':layer,'subspace':'two-stream-transmission-oracle','rank':None,'kind':'clean','state_values':2*master.config.d_model,'baseline':baseline,'clean_reference':reference,**answer(y,bc)})
   write(out/'rows.json',records);print(task,fam,len(records),flush=True);gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTIONS' if any(not g['pass'] for g in gates) else 'PASS','requested_families_per_task':4,'rows':len(records),'scope':'Exploratory all-head coordinate/joint-subspace interventions; true/random norm matched within each rank/site only. Ranks/objects have different budgets and cannot be importance-ranked directly. Readout-only leaves local SSM cache intact; downstream effects may propagate. All clean/counterfactual states offline Oracle; no universal role or new-method claim.'});seal(out)
if __name__=='__main__':main()
