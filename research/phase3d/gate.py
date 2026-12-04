"""CUDA training/inference acceptance for new physical trainable slices."""
import argparse,ast,copy,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,physical,add_adapters,merge,LoRALinear
from phase3b0r_gate import setup
from phase3b0r_packed import attach,pack_model,narrow_cache
from phase3a_dynamic import Session,make_plan
from phase3b0_run import CAL,TOL
from phase3a_run import Guard
from runtime import assert_close
from review_provenance import capture,write,seal
from mamba_ssm.utils.generation import InferenceParams

def ref_function():
 tree=ast.parse((ROOT/'tests/calibration_precision_review.py').read_text())
 function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='reference')
 env={'torch':torch,'F':F};exec(compile(ast.Module(body=[function],type_ignores=[]),'audited_reference','exec'),env)
 return env['reference']

def compare(a,b,tol):
 x=a.detach().double();y=b.detach().double();d=x-y
 r={'relative_l2':float(d.norm()/y.norm().clamp_min(1e-20)),'max_abs':float(d.abs().max())}
 r['pass']=bool(torch.allclose(x,y,atol=tol['atol'],rtol=tol['rtol'])) and r['relative_l2']<=tol['relative_l2']
 return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--config',default='research/phase3d/config.json');a=p.parse_args()
 cfg=json.loads((ROOT/a.config).read_text());setup(cfg,cfg['model']);torch.set_grad_enabled(True)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a)},[a.config,'research/phase3d/TRAINING_PROTOCOL.md',
 'research/phase3d/training.py','research/phase3d/gate.py',cfg['data']+'/calibration.jsonl',CAL[cfg['model']]],models=[cfg['model']]))
 base=load_model(cfg['model']);order=orders(cfg['model']);rows=[json.loads(x) for x in (ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()]
 ids=torch.tensor(rows[0]['tokens'][:265],device='cuda')[None];guard=Guard();records=[];oracle=ref_function()
 gtol=json.loads((ROOT/'configs/calibration-review.json').read_text())['gradient_tolerance']
 for fraction in (1.,*cfg['widths']):
  guard.check();model,selection=physical(base,order,fraction)
  packed=copy.deepcopy(base);attach(packed);pack_model(packed,selection)
  with torch.no_grad():
   expected=Session(512,make_plan(packed));expected.feed(packed,ids[:,:128]);expected=narrow_cache(packed,expected)
   # Static narrow prefill uses the physical model, so compare stateless physical to packed from zero.
   from phase3b0r_packed import PackedSession
   ps=PackedSession(512,make_plan(packed));yp=ps.feed(packed,ids,last_only=False)
   y=model(ids).logits
   assert y.shape==yp.shape,(y.shape,yp.shape)
   checks={'packed_prefill':assert_close(y,yp,TOL)}
   par=InferenceParams(512,1);parts=[model(ids[:,:128],inference_params=par).logits];par.seqlen_offset=128
   for t in ids[:,128:].split(1,dim=1):parts.append(model(t,inference_params=par).logits);par.seqlen_offset+=1
   checks['cache_forward']=assert_close(torch.cat(parts,dim=1),y,TOL)
   checks['cache']=[assert_close(v,ps.cache[i][j],TOL) for i,pair in par.key_value_memory_dict.items() for j,v in enumerate(pair)]
  del packed,ps,expected,par,parts
  if fraction!=1.:
   captured={};handles=[]
   for layer in (0,len(model.backbone.layers)-1):
    def hook(module,args,result,layer=layer):
     captured[layer]={'input':args[0].detach().clone()}
     result.register_hook(lambda g,layer=layer:captured[layer].update({'adjoint':g.detach().clone()}))
     args[0].register_hook(lambda g,layer=layer:captured[layer].update({'input_grad':g.detach().clone()}))
    handles.append(model.backbone.layers[layer].mixer.register_forward_hook(hook))
   model.zero_grad(set_to_none=True);production=model(ids[:,:257]).logits
   objective=F.cross_entropy(production[:,:-1].flatten(0,1),ids[:,1:257].flatten());objective.backward()
   for h in handles:h.remove()
   del production,objective
   for layer in (0,len(model.backbone.layers)-1):
    m=model.backbone.layers[layer].mixer;data=captured[layer]
    with torch.no_grad():actual=m(data['input'])
    params={n:v.detach().double().requires_grad_(True) for n,v in m.named_parameters()};xx=data['input'].double().requires_grad_(True)
    reference=oracle(m,xx,params);grads=torch.autograd.grad((reference*data['adjoint'].double()).sum(),[xx,*params.values()])
    c={'forward':compare(actual,reference,TOL),'input':compare(data['input_grad'],grads[0],gtol),
       'parameters':{n:compare(v.grad,g,gtol) for (n,v),g in zip(m.named_parameters(),grads[1:])},
       'wrong_index_rejected':not compare(data['input_grad'].roll(1,-1),grads[0],gtol)['pass'],
       'scope':'Real independent calibration document, mean language-model loss adjoint, 257-token physical production scan. Random stress failure v4 retained; no universal gradient claim.'}
    write(out/f'gradient-{fraction}-{layer}.json',c)
    assert c['forward']['pass'] and c['input']['pass'] and all(z['pass'] for z in c['parameters'].values()) and c['wrong_index_rejected'],c
    del params,xx,reference,grads,actual
   del captured
   model.zero_grad(set_to_none=True)
  add_adapters(model,cfg['rank'],cfg['lora_alpha'],True)
  optim=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.001)
  for step in range(2):
   optim.zero_grad();z=model(ids[:,:17]).logits
   loss=F.cross_entropy(z[:,:-1].flatten(0,1),ids[:,1:17].flatten());loss.backward()
   assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
   checks['lora_b_grad_norm']=float(model.backbone.layers[0].mixer.in_proj.b.grad.norm())
   checks[f'lora_a_step{step}_grad_norm']=float(model.backbone.layers[0].mixer.in_proj.a.grad.norm())
   assert checks['lora_b_grad_norm']>0
   if step:assert checks['lora_a_step1_grad_norm']>0
   optim.step()
  with torch.no_grad():
   before=model(ids[:,:65]).logits;merge(model);after=model(ids[:,:65]).logits
   checks['merged_forward']=assert_close(after,before,TOL)
  records.append({'fraction':fraction,'checks':checks});write(out/'cases.json',records);print(fraction,'PASS',flush=True)
  del model,optim;torch.cuda.empty_cache()
 # Closed-form LoRA VJP on an independent double-precision linear module.
 layer=LoRALinear(torch.nn.Linear(5,7,device='cuda',dtype=torch.float64),2,4)
 with torch.no_grad():layer.b.normal_()
 x=torch.randn(3,5,device='cuda',dtype=torch.float64,requires_grad=True);weight=torch.randn(3,7,device='cuda',dtype=torch.float64)
 one=(layer(x)*weight).sum();two=(F.linear(x,layer.base.weight+layer.scale*(layer.b@layer.a),layer.base.bias)*weight).sum()
 ga=torch.autograd.grad(one,[x,layer.a,layer.b],retain_graph=True);gb=torch.autograd.grad(two,[x,layer.a,layer.b])
 write(out/'lora-vjp.json',[assert_close(x,y,{'atol':1e-10,'rtol':1e-10,'relative_l2':1e-10}) for x,y in zip(ga,gb)])
 write(out/'summary.json',{'status':'PASS','conditions':len(records),'scope':'New physical trainable scan, VJP, LoRA merge and Native CUDA cache contracts.'});seal(out)

if __name__=='__main__':main()
