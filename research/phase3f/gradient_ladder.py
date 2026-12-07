"""Depth-localized carried-gradient diagnostic; no training authorization."""
import argparse,gc,json
from common import *
from training import add_adapters
from functional_schedule import FunctionalSchedule
from gate import compare,ref_function

def oracle_chain(model,ids,leaves):
 oracle=ref_function();hidden=model.backbone.embedding(ids).detach().double();residual=None;offset=0
 for layer in model.backbone.layers:
  residual=hidden if residual is None else hidden+residual
  x=residual*torch.rsqrt(residual.square().mean(-1,keepdim=True)+layer.norm.eps)*layer.norm.weight.detach().double();m=layer.mixer
  params={k:v.detach().double() for k,v in m.named_parameters() if not k.startswith(('in_proj.','out_proj.'))}
  for key in ('in_proj','out_proj'):
   module=getattr(m,key);aa,bb=leaves[offset:offset+2];offset+=2;params[key+'.weight']=module.base.weight.detach().double()+module.scale*(bb@aa)
   if module.bias is not None:params[key+'.bias']=module.bias.detach().double()
  hidden=oracle(m,x,params)
 residual=hidden+residual;norm=model.backbone.norm_f;x=residual*torch.rsqrt(residual.square().mean(-1,keepdim=True)+norm.eps)*norm.weight.detach().double()
 return nn.functional.linear(x,model.lm_head.weight.detach().double())

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1/language-calibration.jsonl';cfg,out=init(a.output,[data,'configs/calibration-review.json','tests/calibration_precision_review.py']);torch.set_grad_enabled(True);tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];records=[]
 for depth in (2,8,16):
  model=load_model(cfg['model']);model.backbone.layers=nn.ModuleList(list(model.backbone.layers)[:depth]);add_adapters(model,8,16)
  with torch.no_grad():
   for l in model.backbone.layers:
    for m in (l.mixer.in_proj,l.mixer.out_proj):m.b.normal_(std=.001)
  ids=torch.tensor(rows(data)[0]['tokens'][:257],device='cuda')[None];runner=FunctionalSchedule(model,orders(cfg['model']),[1.]);named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
  native=model(ids).logits;loss=nn.functional.cross_entropy(native[:,:-1].flatten(0,1),ids[:,1:].flatten());adj=torch.autograd.grad(loss,native,retain_graph=True)[0].detach();ng=torch.autograd.grad(native,params,grad_outputs=adj)
  for label,sched in [('one',[(257,1.)]),('three',[(64,1.),(128,1.),(65,1.)])]:
   y,_=runner(ids,sched);gg=torch.autograd.grad(y,params,grad_outputs=adj);records.append({'depth':depth,'variant':label,'forward':compare(y,native,TOL),'gradient':[{'name':n,**compare(g,r,tol)} for (n,p),g,r in zip(named,gg,ng)]})
  if depth==2:
   leaves=[p.detach().double().requires_grad_(True) for p in params];y=oracle_chain(model,ids,leaves);eg=torch.autograd.grad((y*adj.double()).sum(),leaves)
   records.append({'depth':depth,'variant':'native_vs_full_chain_fp64','forward':compare(native,y,TOL),'gradient':[{'name':n,**compare(g,r,tol)} for (n,p),g,r in zip(named,ng,eg)]})
  write(out/'rows.json',records);print('depth',depth,flush=True);del model,runner,native,loss,params,named,ng,gg,y;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','thresholds_unchanged':True,'dynamic_training_authorized':False,'scope':'One/two/four pretrained-block truncations, fixed real LM adjoint. Full FP64 chain for one/two blocks. Does not replace failed 24-layer gate.'});seal(out)
if __name__=='__main__':main()
