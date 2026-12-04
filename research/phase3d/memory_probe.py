"""Fresh-process peak check; no diagnostic oracle tensors resident at timing."""
import argparse,gc,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent),str(ROOT/'research/phase3c')]
from training import load_model,orders,merge
from evaluate_static import load_candidate
from performance import NativeSession,nbytes
from phase3b0r_gate import setup
from phase3b0_run import CAL,measure
from phase3b0r_packed import attach,pack_model,PackedSession,buffer_bytes
from phase3a_dynamic import make_plan
from efficiency import graph_gate,call,reset
from review_provenance import capture,write,seal
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--run');p.add_argument('--engine',choices=['native','packed'],required=True);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model']);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 name=Path(a.run).name if a.run else 'full';source=ROOT/'results/phase3d/performance-v2';assert json.loads((source/'summary.json').read_text())['status']=='PASS'
 assert any(r['strategy']==name and r['batch']==16 and r['engine']==a.engine for r in json.loads((source/'rows.json').read_text()))
 artifacts=['research/phase3d/memory_probe.py','research/phase3d/performance.py','research/phase3d/training.py','research/phase3d/evaluate_static.py',
 'research/phase3c/efficiency.py','research/phase3d/config.json',cfg['data']+'/discovery.jsonl',CAL[cfg['model']],'results/phase3d/performance-v2/seal.json']
 if a.run:artifacts += [a.run+'/'+f for f in ('best.pt','seal.json')]
 write(out/'provenance.json',capture({**cfg,**vars(a),'batch':16,'prefix':128,'decode':128,'repeats':3},artifacts,models=[cfg['model']]))
 model=load_model(cfg['model']);model.requires_grad_(False)
 if a.run:
  candidate,_=load_candidate(model,orders(cfg['model']),a.run,cfg);del model;model=merge(candidate);del candidate
 model.requires_grad_(False);weights=nbytes(model)
 if a.engine=='packed':attach(model);pack_model(model,{})
 docs=[json.loads(s) for s in (ROOT/cfg['data']/'discovery.jsonl').read_text().splitlines()];ids=torch.tensor([docs[i%8]['tokens'][:256] for i in range(16)],device='cuda')
 session=NativeSession(16) if a.engine=='native' else PackedSession(4096,make_plan(model));call(model,session,ids[:,:128]);session.params.seqlen_offset=128
 graph,static,output,cold,checks=graph_gate(model,session,ids[:,128:],4);gc.collect();torch.cuda.empty_cache()
 def request():
  if a.engine=='native':session.params.seqlen_offset=0;call(model,session,ids[:,:128]);session.params.seqlen_offset=128
  else:
   temp=PackedSession(4096,session.plan);call(model,temp,ids[:,:128]);reset(session,temp.cache)
  for k in range(128,256):static.copy_(ids[:,k:k+1]);graph.replay()
 request();torch.cuda.synchronize();rows=[]
 for _ in range(3):
  torch.cuda.reset_peak_memory_stats();baseline=torch.cuda.memory_allocated();_,timing=measure(request)
  rows.append({'allocated_before_bytes':baseline,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'time':timing})
 write(out/'rows.json',rows);write(out/'summary.json',{'status':'PASS','strategy':name,'engine':a.engine,'batch':16,'graph_gate':checks,
 'weight_bytes':weights,'packed_extra_bytes':buffer_bytes(model) if a.engine=='packed' else 0,'cache_bytes':sum(t.numel()*t.element_size() for v in session.cache.values() for t in v),
 'peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in rows),'scope':'Fresh process single configuration. Includes Graph and actual packed prefill temporary/copy. No labels or Full Oracle resident; context/driver memory separately in NVML.'});seal(out)
if __name__=='__main__':main()
