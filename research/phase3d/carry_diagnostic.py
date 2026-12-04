"""Separate unchanged LM adjoint, unchunked wrapper, and carried-state gradients."""
import argparse,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,add_adapters
from functional_schedule import FunctionalSchedule
from gate import compare
from phase3b0r_gate import setup
from phase3b0_run import TOL,CAL
from review_provenance import capture,write,seal
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model']);torch.set_grad_enabled(True)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/carry_diagnostic.py','research/phase3d/training.py','research/phase3d/functional_schedule.py',
 'research/phase3d/gate.py','research/phase3d/config.json',cfg['data']+'/calibration.jsonl',CAL[cfg['model']]],models=[cfg['model']]))
 model=load_model(cfg['model']);add_adapters(model,8,16)
 with torch.no_grad():
  for layer in model.backbone.layers:
   for module in (layer.mixer.in_proj,layer.mixer.out_proj):module.b.normal_(std=.001)
 row=json.loads((ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()[0]);ids=torch.tensor(row['tokens'][:257],device='cuda')[None]
 runner=FunctionalSchedule(model,orders(cfg['model']),[1.]);named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
 native=model(ids).logits;loss=F.cross_entropy(native[:,:-1].flatten(0,1),ids[:,1:].flatten());adjoint=torch.autograd.grad(loss,native,retain_graph=True)[0].detach();ng=torch.autograd.grad(native,params,grad_outputs=adjoint)
 tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];records=[]
 for label,schedule in [('one_chunk',[(257,1.)]),('three_chunks',[(64,1.),(128,1.),(65,1.)])]:
  y,_=runner(ids,schedule);grads=torch.autograd.grad(y,params,grad_outputs=adjoint)
  records.append({'variant':label,'forward':compare(y,native,TOL),'gradient':[{'name':n,**compare(g,reference,tol)} for (n,p),g,reference in zip(named,grads,ng)]})
 write(out/'rows.json',records);write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','thresholds_unchanged':True,'scope':'Same frozen actual LM adjoint; diagnostic only, cannot authorize D2 training.'});seal(out)
if __name__=='__main__':main()
