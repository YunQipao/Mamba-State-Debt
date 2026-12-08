"""Existing exact recurrence factors with real Mamba2 grouped B; paused-branch pilot."""
import sys,signal,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'research/phase3i'))
from icommon import *
from iruntime import *
from gpu_pilot import tm

def main():
 signal.alarm(900);data='results/phase3i/data-v1/language-confirmation370.jsonl';extra=[str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.json')]+[data];cfg,out=init('results/private/evidence-driven-redesign/gpu-sharedB-v1',extra,spec={'phase':'evidence-driven-redesign','iteration':'B actual group-shared factors','lengths':[16,64,128],'forks':4});master=load_model('mamba2-130m').requires_grad_(False);model=attach_state(master);tiers=make_tiers(model);bank=rows(data);pid=torch.tensor([bank[0]['tokens'][:128]],device='cuda');prefix=StateSession(tiers);prefix.feed(model,pid);records=[];gates=[];guard=Guard()
 for length in (16,64,128):
  factor_sets=[];tokensets=[];costs=[]
  for branch in range(4):
   guard.check();signals={};originals=[]
   for i,t in enumerate(tiers):
    assert t.groups==1;project=t._project;split=t._split_conv;originals.append((project,split))
    def proj(h,i=i,fn=project):
     z,raw,dt=fn(h);signals.setdefault(i,{})['dt']=dt.detach().clone();return z,raw,dt
    def spl(h,i=i,fn=split):
     x,b,c=fn(h);signals.setdefault(i,{})['x']=x.detach().clone();signals[i]['b']=b.detach().clone();return x,b,c
    t._project=proj;t._split_conv=spl
   ids=torch.tensor([bank[branch+1]['tokens'][128:128+length]],device='cuda');s=prefix.branch()
   try:y,buildtime=tm(lambda:s.feed(model,ids))
   finally:
    for t,(pr,sp) in zip(tiers,originals):t._project=pr;t._split_conv=sp
   torch.cuda.synchronize();start=time.perf_counter();factors={}
   for i,t in enumerate(tiers):
    v=signals[i];dt=nn.functional.softplus(v['dt']+t.dt_bias);rates=dt.double()*t.A.double();after=(rates.flip(1).cumsum(1).flip(1)-rates).exp();u=(v['x'].double()*dt.double()[...,None]*after[...,None]).permute(0,2,3,1).contiguous().float();b=v['b'][:,:,0].contiguous();decay=rates.sum(1).exp().float();factors[i]=(u,b,decay,s.cache[i][0].clone())
   torch.cuda.synchronize();pack=time.perf_counter()-start;signals.clear();restored=restore(prefix,tiers,factors);cc=check_pairs(restored,s);gates.append({'length':length,'branch':branch,'kind':'real_branch_factor_reconstruction','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   # Independent Native Full verifies same actual prefix plus branch tokens.
   from mamba_ssm.utils.generation import InferenceParams
   ni=InferenceParams(4096,1);ny=master(torch.cat((pid,ids),1),inference_params=ni).logits;ns=StateSession(tiers);ns.params.key_value_memory_dict=ni.key_value_memory_dict;cc=[compare(y[:,-1:],ny[:,-1:],TOL),*check_pairs(s,ns)];gates.append({'length':length,'branch':branch,'kind':'native_full','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   # Warming same operations before interleaved repeated measurements.
   workspace=prefix.branch()
   def copy_state():
    for i,pair in workspace.cache.items():
     for j,a in enumerate(pair):a.copy_(s.cache[i][j])
   def replay():
    for i,pair in workspace.cache.items():
     for j,a in enumerate(pair):a.copy_(prefix.cache[i][j])
    workspace.params.seqlen_offset=prefix.offset;workspace.feed(model,ids)
   copy_state();replay();restore(prefix,tiers,factors);measure=[]
   for repeat in range(7):
    _,ct=tm(copy_state);_,rt=tm(replay);_,ft=tm(lambda:restore(prefix,tiers,factors));measure.append({'copy_reuse_seconds':ct,'replay_reuse_seconds':rt,'factor_materialization_seconds':ft})
   factor_sets.append(factors);tokensets.append(ids);costs.append({'branch':branch,'observed_branch_and_logging_seconds':buildtime,'factor_pack_seconds':pack,'measurements':measure});del restored,s,ns,workspace;gc.collect()
  payload=sum(t.numel()*t.element_size() for f in factor_sets for v in f.values() for t in v);rootbytes=cache_bytes(prefix);logs=sum(t.numel()*t.element_size() for t in tokensets);records.append({'length':length,'valid_branches':len(factor_sets),'requested_branches':4,'common_checkpoint_bytes':rootbytes,'factor_and_conv_actual_tensor_bytes':payload,'factor_pause_total_bytes':rootbytes+payload,'dense_pause_without_ancestor_bytes':len(factor_sets)*rootbytes,'serial_materialization_workspace_bytes':rootbytes,'token_pause_with_serial_workspace_bytes':2*rootbytes+logs,'costs':costs,'scope':'Actual branch-specific Full local writes recorded post-Conv; no cross-layer/branch input substitution. Shared B is group1, decay/step size in per-Head U. Records acquired during already-executed full branch; extra logging/pack charged separately. Diagnostic peak includes Native/dense references. Known algebra, not new recovery algorithm.'});write(out/'rows.json',records);del factor_sets,tokensets;gc.collect();torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(records),'scope':'CUDA reconstruction gate not general numerical theorem or Agent throughput. SameFP32 oldtol; no training.'})
def restore(prefix,tiers,factors):
 s=prefix.branch()
 for i,(u,b,d,conv) in factors.items():s.cache[i][1].copy_(prefix.cache[i][1]*d[:,:,None,None]+torch.einsum('bhpl,bln->bhpn',u,b));s.cache[i][0].copy_(conv)
 s.params.seqlen_offset=prefix.offset+next(iter(factors.values()))[0].shape[-1]
 return s
if __name__=='__main__':main()
