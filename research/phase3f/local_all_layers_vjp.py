"""Finite localization after full-chain reference failure: all24 fixed local inputs/adjoints."""
import argparse,gc,time
from common import *
from training import add_adapters
from gate import compare,ref_function

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3d/data-v1/calibration.jsonl';cfg,out=init(a.output,[data,'research/phase3d/carry_diagnostic.py','results/phase3f/full-fp64-vjp-v1/seal.json','configs/calibration-review.json'],spec={'data':data,'diagnostic_seed':847219,'scope':'All24 actual Native local inputs/LM adjoints, not full-chain acceptance'});torch.manual_seed(847219);torch.set_grad_enabled(True);model=load_model();add_adapters(model,8,16)
 with torch.no_grad():
  for l in model.backbone.layers:
   for mod in (l.mixer.in_proj,l.mixer.out_proj):mod.b.normal_(std=.001)
 captured={};hooks=[]
 for i,l in enumerate(model.backbone.layers):
  def hook(mod,args,result,i=i):
   captured[i]={'x':args[0].detach().clone()};result.register_hook(lambda g,i=i:captured[i].update({'g':g.detach().clone()}))
  hooks.append(l.mixer.register_forward_hook(hook))
 ids=torch.tensor(rows(data)[0]['tokens'][:257],device='cuda')[None];native=model(ids).logits;loss=nn.functional.cross_entropy(native[:,:-1].flatten(0,1),ids[:,1:].flatten());loss.backward()
 for h in hooks:h.remove()
 model.zero_grad(set_to_none=True);del native,loss;gc.collect();torch.cuda.empty_cache();tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];oracle=ref_function();records=[];start=time.monotonic();guard=Guard()
 for i,l in enumerate(model.backbone.layers):
  guard.check();m=l.mixer;x=captured[i]['x'].detach().requires_grad_(True);adj=captured[i]['g'];small=[p for mod in (m.in_proj,m.out_proj) for p in (mod.a,mod.b)];xx=x.detach().double().requires_grad_(True);leaves=[p.detach().double().requires_grad_(True) for p in small];params={k:p.detach().double() for k,p in m.named_parameters() if not k.startswith(('in_proj.','out_proj.'))}
  for j,key in enumerate(('in_proj','out_proj')):
   mod=getattr(m,key);params[key+'.weight']=mod.base.weight.detach().double()+mod.scale*(leaves[2*j+1]@leaves[2*j])
   if mod.bias is not None:params[key+'.bias']=mod.bias.detach().double()
  actual=m(x);truth=oracle(m,xx,params);ga=torch.autograd.grad(actual,[x,*small],grad_outputs=adj);gt=torch.autograd.grad(truth,[xx,*leaves],grad_outputs=adj.double());checks=[{'variable':name,**compare(a,b,tol),'reference_norm':float(b.norm()),'actual_norm':float(a.norm())} for name,a,b in zip(('input','in.a','in.b','out.a','out.b'),ga,gt)];records.append({'layer':i,'forward':compare(actual,truth,TOL),'gradient':checks});write(out/'rows.json',records);print(i,sum(c['pass'] for c in checks),max(c['relative_l2'] for c in checks),flush=True);del actual,truth,ga,gt,xx,leaves,params,x;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','layers':24,'tokens':257,'passed_gradient_checks':sum(c['pass'] for r in records for c in r['gradient']),'total_gradient_checks':120,'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':'Fixed actual local input/LM adjoint across ALL24 layers, independent complete FP64 mixer. Even all local passes do not authorize failed full-chain/dynamic training or prove floating conditioning vs implementation cause.'});seal(out)
if __name__=='__main__':main()
