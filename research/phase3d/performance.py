"""Merged static physical models: equal native/packed graph and request costs."""
import argparse,gc,json,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent),str(ROOT/'research/phase3c')]
from training import load_model,orders,physical,merge
from evaluate_static import load_candidate
from phase3b0r_gate import setup
from phase3a_run import Guard
from phase3b0_run import CAL,TOL,measure
from phase3b0r_packed import attach,pack_model,PackedSession,buffer_bytes
from phase3a_dynamic import make_plan
from efficiency import graph_gate,copied,reset,call
from review_provenance import capture,write,seal
from runtime import assert_close
from mamba_ssm.utils.generation import InferenceParams

class NativeSession:
 def __init__(self,batch):self.params=InferenceParams(4096,batch)
 @property
 def cache(self):return self.params.key_value_memory_dict

def nbytes(model):return sum(p.numel()*p.element_size() for p in model.parameters())

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--runs',nargs='*',default=[]);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model'])
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 spec={'batches':[1,16],'prefix':128,'decode':128,'timing_decode':32,'repeats':9,'gate_steps':4,'precision':'float32',
 'scope':'Static deployment only; native and packed full receive same optimization. Graph host-input copies included. No dynamic saving inferred.'}
 artifacts=['research/phase3d/config.json','research/phase3d/training.py','research/phase3d/performance.py',
 'research/phase3d/evaluate_static.py','research/phase3c/efficiency.py',cfg['data']+'/discovery.jsonl',CAL[cfg['model']]]
 artifacts += [r+'/'+f for r in a.runs for f in ('best.pt','seal.json')]
 write(out/'provenance.json',capture({**cfg,**spec,**vars(a)},artifacts,models=[cfg['model']]))
 docs=[json.loads(x) for x in (ROOT/cfg['data']/'discovery.jsonl').read_text().splitlines()]
 candidates=[('full',None),*[(f'untrained-{f:g}',f) for f in cfg['widths']],*[(Path(r).name,r) for r in a.runs]]
 rows=[];guard=Guard()
 for name,item in candidates:
  base=load_model();base.requires_grad_(False);order=orders(cfg['model'])
  if item is None:model=base
  elif isinstance(item,float):model=physical(base,order,item)[0];del base
  else:
   model,_=load_candidate(base,order,item,cfg);del base
   ids=torch.tensor(docs[0]['tokens'][:65],device='cuda')[None];before=model(ids).logits;merge(model);assert_close(model(ids).logits,before,TOL);del ids,before
  model.requires_grad_(False);gc.collect();torch.cuda.empty_cache();weight_bytes=nbytes(model)
  for engine in ('native','packed'):
   if engine=='packed':attach(model);pack_model(model,{})
   for batch in spec['batches']:
    guard.check();ids=torch.tensor([docs[i%len(docs)]['tokens'][:256] for i in range(batch)],device='cuda')
    session=NativeSession(batch) if engine=='native' else PackedSession(4096,make_plan(model))
    prefix=ids[:,:128];tokens=ids[:,128:];t=time.perf_counter();yp=call(model,session,prefix);torch.cuda.synchronize();cold_prefill=time.perf_counter()-t
    session.params.seqlen_offset=128
    # New batch/cache gate, independent stateless full-sequence scan vs cached decode.
    expected=model(ids).logits[:,-4:].clone();got=[]
    for k in range(128):
     y=call(model,session,tokens[:,k:k+1])
     if k>=124:got.append(y.clone())
    check=assert_close(torch.cat(got,1),expected,TOL)
    # Reinitialize to the exact prefill boundary for graph capture and warm-up.
    session.params.seqlen_offset=0;call(model,session,prefix);session.params.seqlen_offset=128
    graph,static,output,capture_seconds,graph_checks=graph_gate(model,session,tokens,4);boundary=copied(session)
    cache_bytes=sum(t.numel()*t.element_size() for v in session.cache.values() for t in v)
    measurements={}
    for mode in ('eager','graph'):
     def decode(length=32):
      for k in range(length):
       if mode=='graph':static.copy_(tokens[:,k:k+1]);graph.replay()
       else:call(model,session,tokens[:,k:k+1])
     def request():
      if engine=='native':
       session.params.seqlen_offset=0;call(model,session,prefix);session.params.seqlen_offset=128
      else:
       # Packed prefill allocates new state; preserve captured addresses and count the copy.
       temp=PackedSession(4096,session.plan);call(model,temp,prefix);reset(session,temp.cache)
      decode(128)
     decode();request();torch.cuda.synchronize();values=[]
     for repeat in range(spec['repeats']):
      guard.check();reset(session,boundary);torch.cuda.reset_peak_memory_stats()
      _,latency=measure(decode);_,request_latency=measure(request)
      values.append({'repeat':repeat,'decode':latency,'request':request_latency,
       'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved()})
     measurements[mode]=values
    rows.append({'strategy':name,'engine':engine,'batch':batch,'native_cache_gate':check,'graph_gate':graph_checks,
     'weight_bytes':weight_bytes,'packed_extra_bytes':buffer_bytes(model) if engine=='packed' else 0,'cache_bytes':cache_bytes,
     'cold_prefill_seconds':cold_prefill,'graph_capture_seconds':capture_seconds,'measurements':measurements})
    write(out/'rows.json',rows);print(name,engine,batch,'PASS',flush=True)
    del graph,static,output,boundary,session,ids,tokens,prefix,yp,expected,got,y
    gc.collect();torch.cuda.empty_cache()
  del model;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','conditions':len(rows),**spec});seal(out)
if __name__=='__main__':main()
