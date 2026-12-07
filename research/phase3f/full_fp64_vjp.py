"""Single bounded full24-layer/257-token FP64 VJP reference on ORIGINAL D calibration.

Same fixed real LM output adjoint for all paths. No training or tolerance change.
"""
import argparse,gc,time
from common import *
from training import add_adapters
from functional_schedule import FunctionalSchedule
from gradient_depth import oracle_chain
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3d/data-v1/calibration.jsonl';cfg,out=init(a.output,[data,'research/phase3d/carry_diagnostic.py','research/phase3d/config.json','configs/calibration-review.json'],spec={'diagnostic_seed':847219,'layers':24,'tokens':257,'oracle':'Full chain pure PyTorch FP64 with fixed Native LM adjoint'});torch.manual_seed(847219);torch.set_grad_enabled(True);model=load_model();add_adapters(model,8,16)
 with torch.no_grad():
  for layer in model.backbone.layers:
   for module in (layer.mixer.in_proj,layer.mixer.out_proj):module.b.normal_(std=.001)
 ids=torch.tensor(rows(data)[0]['tokens'][:257],device='cuda')[None];runner=FunctionalSchedule(model,orders(cfg['model']),[1.]);named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named];native=model(ids).logits;loss=nn.functional.cross_entropy(native[:,:-1].flatten(0,1),ids[:,1:].flatten());adj=torch.autograd.grad(loss,native,retain_graph=True)[0].detach();ng=torch.autograd.grad(native,params,grad_outputs=adj);ny=native.detach();del native,loss;records=[];allgrads={'native':ng};tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];start=time.monotonic()
 for name,schedule in [('one',[(257,1.)]),('three',[(64,1.),(128,1.),(65,1.)])]:
  y,_=runner(ids,schedule);gg=torch.autograd.grad(y,params,grad_outputs=adj);allgrads[name]=tuple(g.detach() for g in gg);records.append({'variant':name+'_vs_native','forward':compare(y,ny,TOL),'gradient':[{'name':n,**compare(g,r,tol)} for (n,p),g,r in zip(named,gg,ng)]});write(out/'rows.json',records);del y,gg;gc.collect();torch.cuda.empty_cache()
 status='DIAGNOSTIC_COMPLETE'
 try:
  leaves=[p.detach().double().requires_grad_(True) for p in params];torch.cuda.reset_peak_memory_stats();y64=oracle_chain(model,ids,leaves);truth=torch.autograd.grad(y64,leaves,grad_outputs=adj.double());fwd=compare(ny,y64,TOL)
  for name,grads in allgrads.items():records.append({'variant':name+'_vs_full_chain_fp64','forward_native_fp64':fwd,'gradient':[{'name':n,**compare(g,t,tol)} for (n,p),g,t in zip(named,grads,truth)]})
  negative=compare(ng[0].roll(1,-1),truth[0],tol);assert not negative['pass'],'Wrong gradient index negative not detected';write(out/'negative.json',negative)
 except torch.OutOfMemoryError as exc:
  status='BLOCKED_FP64_MEMORY';write(out/'resource_failure.json',{'error':str(exc),'scope':'No retry or model/precision reduction counted as a full-chain pass.'})
 write(out/'rows.json',records);write(out/'summary.json',{'status':status,'layers':24,'input_tokens':257,'seed':847219,'fixed_lm_adjoint':True,'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'thresholds_unchanged':True,'dynamic_training_authorized':False,'scope':'Original D calibration input and seed, full-chain FP64 diagnostic. Native/one/three each96 gradients. Forward-only or a relative ranking is not correctness acceptance.'});seal(out);print(status,flush=True)
if __name__=='__main__':main()
