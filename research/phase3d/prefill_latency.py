"""Warm model-only TTFT, separately measured rather than request-minus-decode."""
import argparse,gc,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,physical,merge
from evaluate_static import load_candidate
from performance import NativeSession
from phase3b0r_gate import setup
from phase3b0_run import CAL,measure
from phase3a_run import Guard
from phase3a_dynamic import make_plan
from phase3b0r_packed import attach,pack_model,PackedSession
from review_provenance import capture,write,seal
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--runs',nargs='*',default=[]);a=p.parse_args();cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model'])
 accepted=ROOT/'results/phase3d/performance-v2';assert json.loads((accepted/'summary.json').read_text())['status']=='PASS';gates=json.loads((accepted/'rows.json').read_text())
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 artifacts=['research/phase3d/prefill_latency.py','research/phase3d/performance.py','research/phase3d/training.py','research/phase3d/evaluate_static.py',
 'research/phase3d/config.json',cfg['data']+'/discovery.jsonl',CAL[cfg['model']],'results/phase3d/performance-v2/seal.json']+[r+'/'+f for r in a.runs for f in ('best.pt','seal.json')]
 write(out/'provenance.json',capture({**cfg,**vars(a),'prefix':128,'repeats':9},artifacts,models=[cfg['model']]))
 docs=[json.loads(s) for s in (ROOT/cfg['data']/'discovery.jsonl').read_text().splitlines()];rows=[];guard=Guard()
 for name,item in [('full',None),*[(f'untrained-{f:g}',f) for f in cfg['widths']],*[(Path(r).name,r) for r in a.runs]]:
  base=load_model(cfg['model']);base.requires_grad_(False);order=orders(cfg['model'])
  if item is None:model=base
  elif isinstance(item,float):model=physical(base,order,item)[0];del base
  else:model,_=load_candidate(base,order,item,cfg);del base;merge(model)
  model.requires_grad_(False)
  for engine in ('native','packed'):
   if engine=='packed':attach(model);pack_model(model,{})
   for batch in (1,16):
    guard.check();assert any(r['strategy']==name and r['engine']==engine and r['batch']==batch for r in gates)
    ids=torch.tensor([docs[i%len(docs)]['tokens'][:128] for i in range(batch)],device='cuda');session=NativeSession(batch) if engine=='native' else PackedSession(4096,make_plan(model))
    def prefill():return model(ids,inference_params=session.params,num_last_tokens=1).logits
    prefill();torch.cuda.synchronize();values=[]
    for _ in range(9):guard.check();_,timing=measure(prefill);values.append(timing)
    rows.append({'strategy':name,'engine':engine,'batch':batch,'warm_model_only_ttft':values,
     'scope':'GPU-resident token IDs, warm weights/kernels; includes prefill/cache writes and next-token logits. Excludes transport/tokenization/sampling, no claim of serving TTFT or Graph-cache layout copy.'})
    write(out/'rows.json',rows);del session,ids;gc.collect();torch.cuda.empty_cache()
  del model;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','conditions':len(rows),'prefix':128,'repeats':9,'scope':'Separate warm prefill TTFT, inherited exact corresponding performance-v2 model/cache gates.'});seal(out)
if __name__=='__main__':main()
