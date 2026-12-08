"""Frozen FP32 engineering pilots; no new quality confirmation or novel algorithm claim."""
import argparse,sys,time,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'research/phase3i'))
from icommon import *
from iruntime import *
from h_runtime import compact_build
from mamba_ssm.utils.generation import InferenceParams
from selection import resident

def tm(fn):
 torch.cuda.synchronize();start=time.perf_counter();v=fn();torch.cuda.synchronize();return v,time.perf_counter()-start

def main():
 signal.alarm(900)
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['A','B'],required=True);p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3i/data-v1/language-confirmation370.jsonl';extra=[str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.json')]+[data,'results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json'];cfg,out=init(a.output,extra,spec={**vars(a),'phase':'evidence-driven-redesign','scope':'FP32 engineering Discovery only, inherited inputs reused, not new Confirmation'});master=load_model('mamba2-130m').requires_grad_(False);bank=rows(data);results=[];gates=[];guard=Guard()
 if a.mode=='A':
  model,compact,padded,desc=compact_build(master,'sparfull-112');full=make_tiers(model);bucket=[]
  for t in compact:
   e=next(x for x in (16,32,64,96,128) if x>=t.d_state);q=nn.functional.pad(t.q,(0,e-t.d_state)).contiguous();b=t.share_q(q);b.__class__=StateTier;bucket.append(b)
  for batch in (1,16):
   ids=torch.tensor([bank[0]['tokens'][:160]]*batch,device='cuda');reference=StateSession(compact,batch);ry=reference.feed(model,ids[:,:128]);cold=[]
   for name,tiers in [('state-full',full),('H-compact-workspace128',compact),('bucket-direct',bucket)]:
    guard.check();s=StateSession(tiers,batch);y,first=tm(lambda:s.feed(model,ids[:,:128]));ref=StateSession(tiers,batch);whole=ref.feed(model,ids);vals=[]
    for k in range(128,160):vals.append(s.feed(model,ids[:,k:k+1]))
    checks=[compare(torch.cat(vals,1),whole[:,128:],TOL),*check_pairs(s,ref)]
    if name=='bucket-direct':
     cr=reference.branch();cy=cr.feed(model,ids[:,128:160]);checks.append(compare(torch.cat(vals,1),cy,TOL))
     for i,t in enumerate(compact):checks.extend([compare(s.cache[i][0],cr.cache[i][0],TOL),compare(s.cache[i][1][...,:t.d_state],cr.cache[i][1],TOL)])
    if name=='state-full':
     native=InferenceParams(4096,batch);ny=master(ids,inference_params=native).logits;checks.append(compare(whole,ny,TOL))
    gates.append({'batch':batch,'engine':name,'pass':all(c['pass'] for c in checks),'checks':checks});write(out/'gates.json',gates)
    if not gates[-1]['pass']:continue
    def req():
     z=StateSession(tiers,batch);z.feed(model,ids[:,:128])
     for k in range(128,160):z.feed(model,ids[:,k:k+1])
     return z
    req();measure=[]
    for k in range(5):
     guard.check();_,seconds=tm(req);measure.append(seconds)
    results.append({'mode':'A','batch':batch,'engine':name,'request_seconds':measure,'cold_prefill_seconds':first,'cache_bytes':cache_bytes(s),'ranks':[t.d_state for t in tiers],'model_plus_used_tier_unique_bytes':resident(model,tiers),'scope':'Eager same model/precision/workload optimization. Diagnostic copies resident; not final peak or strongest Graph baseline. Fixed H semantic subspace, zero-extended execution coordinates.'});write(out/'rows.json',results)
 else:
  model=attach_state(master);full=make_tiers(model);prefix=StateSession(full);pid=torch.tensor([bank[0]['tokens'][:128]],device='cuda');prefix.feed(model,pid)
  for length in (16,128,384):
   for count in (4,16):
    guard.check();pool=[];logs=[];build=[];native_checks=[]
    for k in range(count):
     tokens=torch.tensor([bank[k+1]['tokens'][128:128+length]],device='cuda');logs.append(tokens);s=prefix.branch();got,seconds=tm(lambda:s.feed(model,tokens));pool.append(s);build.append(seconds)
     if k==0:
      ni=InferenceParams(4096,1);ny=master(torch.cat((pid,tokens),1),inference_params=ni).logits;nr=StateSession(full);nr.params.key_value_memory_dict=ni.key_value_memory_dict;native_checks=[compare(got[:,-1:],ny[:,-1:],TOL),*check_pairs(s,nr)]
    clone_times=[];replay_times=[];cc=list(native_checks)
    for k in range(count):
     z,ct=tm(pool[k].branch);clone_times.append(ct);re,rt=tm(lambda:replay(model,prefix,logs[k]));replay_times.append(rt);cc.extend(check_pairs(z,re));del z,re
    gates.append({'length':length,'forks':count,'pass':all(x['pass'] for x in cc),'checks':cc});write(out/'gates.json',gates)
    if gates[-1]['pass']:results.append({'mode':'B','length':length,'forks':count,'snapshot_clone_seconds':clone_times,'replay_seconds':replay_times,'already_executed_branch_build_seconds':build,'dense_pause_cache_bytes':sum(cache_bytes(s) for s in pool),'lazy_pause_ancestor_plus_token_bytes':cache_bytes(prefix)+sum(x.numel()*x.element_size() for x in logs),'serial_restore_workspace_bytes':cache_bytes(prefix),'dense_retained_ancestor_bytes':cache_bytes(prefix),'scope':'Actual full-model distinct teacher-forced branch histories. Lazy representation discards already-built state; initial execution not avoided. One serial recovery workspace, not concurrent16. Clone and replay latencies include allocation; not a complete Agent throughput benchmark. Fixed per-layer factor manager only CPU-qualified.'});write(out/'rows.json',results)
    del pool,logs;gc.collect();torch.cuda.empty_cache()
 finish(out,{'status':'PASS' if all(x['pass'] for x in gates) else 'COMPLETE_WITH_REJECTIONS','mode':a.mode,'rows':len(results),'scope':'Engineering pilot with reused independent-of-I-input-role tokens, not new final evaluation. No threshold changes. No BF16 or dynamic training.'})
def replay(model,prefix,ids):
 s=prefix.branch();s.feed(model,ids);return s
if __name__=='__main__':main()
