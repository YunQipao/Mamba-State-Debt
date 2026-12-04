"""Locate carried-state backward error using fixed real local histories and FP64."""
import argparse,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,add_adapters
from functional_schedule import FunctionalSchedule
from gate import compare,ref_function
from phase3b0r_gate import setup
from phase3b0_run import TOL,CAL
from review_provenance import capture,write,seal
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model']);torch.set_grad_enabled(True)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/local_carry_vjp.py','research/phase3d/training.py','research/phase3d/functional_schedule.py',
 'research/phase3d/gate.py','research/phase3d/config.json',cfg['data']+'/calibration.jsonl',CAL[cfg['model']]],models=[cfg['model']]))
 model=load_model(cfg['model']);add_adapters(model,8,16);data={};handles=[]
 with torch.no_grad():
  for layer in model.backbone.layers:
   for module in (layer.mixer.in_proj,layer.mixer.out_proj):module.b.normal_(std=.001)
 for i in (0,23):
  def hook(m,args,result,i=i):
   data[i]={'x':args[0].detach()};result.register_hook(lambda g,i=i:data[i].update({'g':g.detach()}))
  handles.append(model.backbone.layers[i].mixer.register_forward_hook(hook))
 row=json.loads((ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()[0]);ids=torch.tensor(row['tokens'][:257],device='cuda')[None]
 logits=model(ids).logits;loss=F.cross_entropy(logits[:,:-1].flatten(0,1),ids[:,1:].flatten());loss.backward()
 for h in handles:h.remove()
 del logits,loss
 runner=FunctionalSchedule(model,orders(cfg['model']),[1.]);oracle=ref_function();tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];records=[]
 for i in (0,23):
  m=model.backbone.layers[i].mixer;x=data[i]['x'].detach().requires_grad_(True);g=data[i]['g'];modules=(m.in_proj,m.out_proj)
  small=[q for module in modules for q in (module.a,module.b)];leaves=[q.detach().double().requires_grad_(True) for q in small];xx=x.detach().double().requires_grad_(True)
  params={k:v.detach().double() for k,v in m.named_parameters() if not k.startswith(('in_proj.','out_proj.'))}
  for j,key in enumerate(('in_proj','out_proj')):
   module=modules[j];params[key+'.weight']=module.base.weight.detach().double()+module.scale*(leaves[2*j+1]@leaves[2*j])
   if module.bias is not None:params[key+'.bias']=module.bias.detach().double()
  expected=oracle(m,xx,params);eg=torch.autograd.grad((expected*g.double()).sum(),[xx,*leaves])
  for label,chunks in [('native',None),('one_chunk',[257]),('three_chunks',[64,128,65])]:
   if chunks is None:y=m(x)
   else:
    state=None;ys=[];offset=0
    for length in chunks:y,state=runner.mixer(m,x[:,offset:offset+length],runner.layouts[1.][i],state);ys.append(y);offset+=length
    y=torch.cat(ys,1)
   grads=torch.autograd.grad((y*g).sum(),[x,*small]);records.append({'layer':i,'variant':label,'forward':compare(y,expected,TOL),
    'gradients':[{'name':n,**compare(a,b,tol)} for n,a,b in zip(['input','in.a','in.b','out.a','out.b'],grads,eg)]})
   write(out/'rows.json',records)
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','scope':'Independent complete FP64 local mixer with actual LM activation/adjoint. No threshold relaxation or new numerical patch.'});seal(out)
if __name__=='__main__':main()
