"""Static Native training only: actual selected weights, true LM local FP64 VJP."""
import argparse,gc
from common import *
from training import add_adapters,merge
from gate import compare,ref_function

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1/language-calibration.jsonl';mp='results/phase3e/mappings-v2/mappings.json';cfg,out=init(a.output,[data,mp,'research/phase3f/PROTOCOL.md','tests/calibration_precision_review.py','configs/calibration-review.json']);torch.set_grad_enabled(True);master=load_model(cfg['model']);mappings=json.loads((ROOT/mp).read_text());tol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance'];records=[];oracle=ref_function();ids=torch.tensor(rows(data)[0]['tokens'][:129],device='cuda')[None]
 for name in ('gradient','joint','gradient_legacy_anchor'):
  selection={int(k):v for k,v in mappings[name]['selection'].items()};model=physical_selection(master,selection);before=model(ids).logits.detach();add_adapters(model,8,16);assert_close(model(ids).logits,before,TOL)
  with torch.no_grad():
   for l in model.backbone.layers:
    for mod in (l.mixer.in_proj,l.mixer.out_proj):mod.b.normal_(std=.001)
  data_local={};hooks=[]
  for i in (0,23):
   def hook(m,args,result,i=i):
    data_local[i]={'x':args[0].detach()};result.register_hook(lambda g,i=i:data_local[i].update({'g':g.detach()}))
   hooks.append(model.backbone.layers[i].mixer.register_forward_hook(hook))
  logits=model(ids).logits;loss=nn.functional.cross_entropy(logits[:,:-1].flatten(0,1),ids[:,1:].flatten());loss.backward()
  for h in hooks:h.remove()
  for i in (0,23):
   m=model.backbone.layers[i].mixer;x=data_local[i]['x'].detach().requires_grad_(True);g=data_local[i]['g'];mods=(m.in_proj,m.out_proj);small=[q for mod in mods for q in (mod.a,mod.b)];leaves=[q.detach().double().requires_grad_(True) for q in small];xx=x.detach().double().requires_grad_(True);params={k:v.detach().double() for k,v in m.named_parameters() if not k.startswith(('in_proj.','out_proj.'))}
   for j,key in enumerate(('in_proj','out_proj')):
    mod=mods[j];params[key+'.weight']=mod.base.weight.detach().double()+mod.scale*(leaves[2*j+1]@leaves[2*j])
    if mod.bias is not None:params[key+'.bias']=mod.bias.detach().double()
   y64=oracle(m,xx,params);g64=torch.autograd.grad((y64*g.double()).sum(),[xx,*leaves]);y=m(x);gg=torch.autograd.grad((y*g).sum(),[x,*small]);checks=[compare(u,v,tol) for u,v in zip(gg,g64)]
   records.append({'strategy':name,'layer':i,'gradients':checks});write(out/'rows.json',records);assert all(r['pass'] for r in checks),'static actual-weight local VJP failed'
  pre=model(ids).logits.detach();merge(model);assert_close(model(ids).logits,pre,TOL);del model,logits,loss;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','scope':'New Gradient/Joint physical selections: Native static LM first/last local FP64 VJP, zero-LoRA and merge. Does not authorize cross-block or dynamic training.'});seal(out)
if __name__=='__main__':main()
