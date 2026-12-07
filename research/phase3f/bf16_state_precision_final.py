"""New bounded control: BF16 weights/activations with explicit FP32 SSM cache on BOTH paths.

This changes cache precision/storage; never report as ordinary all-BF16 deployment.
"""
import argparse,gc
from common import *
from gate import compare
from phase3b0r_gate import width_plan
from phase3b0r_packed import attach,pack_model,narrow_cache
from phase3a_dynamic import Session,make_plan

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1/language-calibration.jsonl';cfg,out=init(a.output,[data,'results/phase3f/bf16-fp32-state-v1/provenance.json','results/phase3f/bf16-fp32-state-v1/rows.json','results/phase3f/bf16-fp32-state-v2/provenance.json'],spec={'weight_activation_dtype':'bfloat16','ssm_cache_dtype':'float32','conv_cache_dtype':'bfloat16','thresholds_unchanged':True});model=load_model().to(torch.bfloat16);attach(model);full=make_plan(model);order=orders(cfg['model']);guard=Guard();docs=rows(data);records=[{**r,'source_run':'results/phase3f/bf16-fp32-state-v1'} for r in json.loads((ROOT/'results/phase3f/bf16-fp32-state-v1/rows.json').read_text())];completed={(r['batch'],r['fraction']) for r in records}
 for layer in model.backbone.layers:
  m=layer.mixer
  def validate(u,conv,state,m=m):
   assert u.ndim==3 and u.shape[1]>=1
   assert conv.device==u.device and state.device==u.device and conv.dtype==u.dtype==torch.bfloat16 and state.dtype==(torch.bfloat16 if u.shape[1]>1 else torch.float32)
   assert tuple(conv.shape)==(u.shape[0],m.d_ssm+2*m.ngroups*m.d_state,m.d_conv)
   assert tuple(state.shape)==(u.shape[0],m.nheads,m.headdim,m.d_state)
  m._validate_cache=validate
 import phase3b0r_packed as packed
 original=packed.selective_state_update
 def materialized(state,x,dt,A,B,C,D,**kw):return original(state,x,dt.contiguous(),A.contiguous(),B,C,D.contiguous(),**{k:v.contiguous() if isinstance(v,torch.Tensor) else v for k,v in kw.items()})
 packed.selective_state_update=materialized
 for batch in (1,16):
  for fraction in (1.,5/6):
   if (batch,fraction) in completed:continue
   ids=torch.tensor([docs[i%8]['tokens'][:256] for i in range(batch)],device='cuda');initial=Session(2048,full);initial.params.max_batch_size=batch;model(ids[:,:128],inference_params=initial.params);initial.params.seqlen_offset=128
   for i,pair in initial.cache.items():initial.cache[i]=(pair[0],pair[1].float())
   plan,sel=width_plan(model,order,fraction);pack_model(model,sel);actual=narrow_cache(model,initial);expected=initial.branch();expected.select(plan);actual.params.max_batch_size=batch;expected.params.max_batch_size=batch;checks=[]
   for step,token in enumerate(ids[:,128:].split(1,1)):
    guard.check();y=model(token,inference_params=actual.params).logits;r=model(token,inference_params=expected.params).logits;actual.params.seqlen_offset+=1;expected.params.seqlen_offset+=1;c={'step':step+1,'logits':compare(y,r,TOL)}
    if step in (0,7,31,127):c['cache']=[{'layer':i,'conv':compare(actual.cache[i][0],expected.cache[i][0].index_select(1,l.mixer.packed.conv_ids),TOL),'ssm':compare(actual.cache[i][1],expected.cache[i][1].index_select(1,l.mixer.packed.head_ids),TOL)} for i,l in enumerate(model.backbone.layers)]
    checks.append(c)
   passed=all(c['logits']['pass'] and all(v['conv']['pass'] and v['ssm']['pass'] for v in c.get('cache',[])) for c in checks);records.append({'batch':batch,'fraction':fraction,'pass':passed,'checks':checks,'packed_cache_bytes':sum(t.numel()*t.element_size() for pair in actual.cache.values() for t in pair),'logical_cache_bytes':sum(t.numel()*t.element_size() for pair in expected.cache.values() for t in pair)});write(out/'rows.json',records);print(batch,fraction,passed,flush=True);del initial,actual,expected;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','passed':sum(r['pass'] for r in records),'configs':len(records),'scope':'Control-only explicit cache dtype contract, shapes/devices kept strict; after128-token BF16 prefill convert identical SSM caches to FP32. New FP32 SSM cache/BF16 activation precision control; equal on both paths, cache byte increase charged. Does not replace old all-BF16 failures or authorize BF16 training/performance.'});seal(out)
if __name__=='__main__':main()
