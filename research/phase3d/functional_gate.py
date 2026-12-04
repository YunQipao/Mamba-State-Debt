"""Prospective optional D2 gate: official carried-state VJP, no inference autograd."""
import argparse,copy,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,physical,add_adapters,merge
from functional_schedule import FunctionalSchedule
from gate import compare
from phase3b0r_gate import setup
from phase3b0_run import CAL,TOL
from review_provenance import capture,write,seal
from runtime import assert_close
from mamba_ssm.utils.generation import InferenceParams
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model']);torch.set_grad_enabled(True)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/functional_schedule.py','research/phase3d/functional_gate.py',
 'research/phase3d/training.py','research/phase3d/gate.py','research/phase3d/config.json','research/phase3d/D2_PROTOCOL.md',cfg['data']+'/calibration.jsonl',CAL[cfg['model']]],models=[cfg['model']]))
 master=load_model(cfg['model']);add_adapters(master,cfg['rank'],cfg['lora_alpha']);order=orders(cfg['model'])
 with torch.no_grad():
  for layer in master.backbone.layers:
   for module in (layer.mixer.in_proj,layer.mixer.out_proj):module.b.normal_(std=.001)
 runner=FunctionalSchedule(master,order,[1.,2/3,3/4,5/6]);r=json.loads((ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()[0]);ids=torch.tensor(r['tokens'][:257],device='cuda')[None]
 records=[]
 for fraction in (1.,2/3,3/4,5/6):
  reference,selection=physical(master,order,fraction);add_adapters(reference,cfg['rank'],cfg['lora_alpha'])
  with torch.no_grad():
   for i,layer in enumerate(reference.backbone.layers):
    src=master.backbone.layers[i].mixer;dst=layer.mixer;layout=runner.layouts[fraction][i]
    dst.in_proj.a.copy_(src.in_proj.a);dst.in_proj.b.copy_(src.in_proj.b.index_select(0,layout['inrows']))
    dst.out_proj.a.copy_(src.out_proj.a.index_select(1,layout['features']));dst.out_proj.b.copy_(src.out_proj.b)
   expected=reference(ids).logits;one,states=runner(ids,[(257,fraction)]);chunks,carried=runner(ids,[(64,fraction),(128,fraction),(65,fraction)])
   checks={'native':assert_close(one,expected,TOL),'carried':assert_close(chunks,expected,TOL)}
   merge(reference);cache=InferenceParams(512,1);reference(ids,inference_params=cache)
   checks['state']=[assert_close(pair[j].index_select(1,runner.layouts[fraction][i]['conv_ids' if j==0 else 'heads']),cache.key_value_memory_dict[i][j],TOL)
    for i,pair in enumerate(carried) for j in (0,1)]
   corrupt=[(cv,ss.roll(1,1)) for cv,ss in carried];nextids=ids[:,-1:];good,_=runner.chunk(nextids,fraction,carried);bad,_=runner.chunk(nextids,fraction,corrupt)
   checks['wrong_state_rejected']=not compare(bad,good,TOL)['pass'];assert checks['wrong_state_rejected']
  records.append({'fraction':fraction,'checks':checks});write(out/'cases.json',records);del reference
 # Compare complete LM-loss gradients, including dfinal/dinitial paths, against unchunked native.
 params=[p for p in master.parameters() if p.requires_grad];native=master(ids).logits;loss=F.cross_entropy(native[:,:-1].flatten(0,1),ids[:,1:].flatten());expected=torch.autograd.grad(loss,params)
 actual,_=runner(ids,[(64,1.),(128,1.),(65,1.)]);objective=F.cross_entropy(actual[:,:-1].flatten(0,1),ids[:,1:].flatten());grads=torch.autograd.grad(objective,params)
 tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];checks=[compare(a,b,tol) for a,b in zip(grads,expected)];write(out/'gradients.json',checks)
 assert all(r['pass'] for r in checks),'functional carried-state gradient gate failed; no training permitted'
 write(out/'summary.json',{'status':'PASS','scope':'Optional D2 functional full/narrow chunk carry and full LM-loss VJP. Dense Freeze of inactive Conv/SSM, no in-place inference-cache autograd.'});seal(out)
if __name__=='__main__':main()
