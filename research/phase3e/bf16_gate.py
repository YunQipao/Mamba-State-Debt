"""Bounded extension of the 3D materialization control, unchanged strict tolerance."""
import argparse,gc,time
from common import *
from training import orders
from gate import compare
from phase3b0r_gate import width_plan
from phase3b0r_packed import attach,pack_model,narrow_cache
from phase3a_dynamic import Session,make_plan

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--batches',nargs='+',type=int,default=[1,16]);a=p.parse_args();data='results/phase3e/data-v2/wiki-calibration.jsonl';cfg,out=init(a.output,[data,'research/phase3d/bf16_trace.py']);model=load_model(cfg['model']).to(torch.bfloat16);attach(model);full=make_plan(model);order=orders(cfg['model']);guard=Guard()
 import phase3b0r_packed as packed
 original=packed.selective_state_update
 def materialized(state,x,dt,A,B,C,D,**kw):
  return original(state,x,dt.contiguous(),A.contiguous(),B,C,D.contiguous(),**{k:v.contiguous() if isinstance(v,torch.Tensor) else v for k,v in kw.items()})
 packed.selective_state_update=materialized;records=[];docs=rows(data)
 for batch in a.batches:
  for fraction in (1.,5/6,.5):
   guard.check();ids=torch.tensor([docs[i%len(docs)]['tokens'][:256] for i in range(batch)],device='cuda');initial=Session(1024,full);initial.params.max_batch_size=batch;initial.params.seqlen_offset=0;model(ids[:,:128],inference_params=initial.params);initial.params.seqlen_offset=128;plan,sel=width_plan(model,order,fraction);pack_model(model,sel)
   actual=narrow_cache(model,initial);expected=initial.branch();expected.select(plan);actual.params.max_batch_size=batch;expected.params.max_batch_size=batch;checks=[];started=time.monotonic()
   # Continue all128 tokens, preserve every failure rather than terminate at first.
   for step,token in enumerate(ids[:,128:].split(1,dim=1)):
    guard.check();y=model(token,inference_params=actual.params,num_last_tokens=1).logits;ref=model(token,inference_params=expected.params,num_last_tokens=1).logits;actual.params.seqlen_offset+=1;expected.params.seqlen_offset+=1;checks.append({'step':step+1,'logits':compare(y,ref,TOL)})
    if step in (0,7,31,127):
     checks[-1]['cache']=[{'layer':i,'conv':compare(actual.cache[i][0],expected.cache[i][0].index_select(1,l.mixer.packed.conv_ids),TOL),'ssm':compare(actual.cache[i][1],expected.cache[i][1].index_select(1,l.mixer.packed.head_ids),TOL)} for i,l in enumerate(model.backbone.layers)]
   passed=all(c['logits']['pass'] and all(v['conv']['pass'] and v['ssm']['pass'] for v in c.get('cache',[])) for c in checks)
   records.append({'batch':batch,'fraction':fraction,'steps':128,'pass':passed,'seconds':time.monotonic()-started,'checks':checks});write(out/'rows.json',records);print(batch,fraction,passed,flush=True)
   del actual,expected,initial;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','passed_configs':sum(r['pass'] for r in records),'configs':len(records),'thresholds_unchanged':True,'accepted_for_performance':all(r['pass'] for r in records),'scope':'Same BF16 Native/Logical reference; all128 continuation tokens and four cache checkpoints. Materialization cost NOT measured as speed result.'});seal(out)
if __name__=='__main__':main()
