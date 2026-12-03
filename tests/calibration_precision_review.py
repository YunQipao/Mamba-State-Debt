"""Real learned-mixer VJPs and fresh, fully sourced legacy grad*weight calibration."""
import argparse,gc,json,time,traceback
from pathlib import Path
import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from allocation import compute_grad_weight_head_orders
from recall_review import exclusivity
from review_provenance import ROOT,capture,write,seal
from scan_precision import enable
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/calibration-review.json');p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--layers',nargs='+',type=int);p.add_argument('--no-recalibrate',action='store_true');a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
if out.exists():raise RuntimeError('Preserve prior evidence; use a new directory')
out.mkdir(parents=True);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;enable();torch.empty(1,device='cuda');torch.cuda.synchronize();exclusivity();write(out/'provenance.json',capture({**cfg,**vars(a)},files=[a.config,cfg['calibration_source'],'results/public/data_manifest.json'],models=[a.model]))
rows=[json.loads(x) for x in (ROOT/cfg['calibration_source']).read_text().splitlines()];assert len(rows)==cfg['calibration_documents'];m=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/a.model),device='cuda',dtype=torch.float32).eval()
for layer in m.backbone.layers:layer.mixer.chunk_size=256
worst=max(range(len(m.backbone.layers)),key=lambda i:float(m.backbone.layers[i].mixer.A_log.detach().exp().max()));layers=sorted(set(a.layers)) if a.layers else sorted({0,worst});data={};handles=[]
for layer_id in layers:
 def hook(module,args,result,layer_id=layer_id):
  data[layer_id]={'input':args[0].detach().clone()}
  def incoming(g):data[layer_id]['output_gradient']=g.detach().clone()
  def outgoing(g):data[layer_id]['input_gradient']=g.detach().clone()
  result.register_hook(incoming);args[0].register_hook(outgoing)
 handles.append(m.backbone.layers[layer_id].mixer.register_forward_hook(hook))
start=time.perf_counter();ids=torch.tensor(rows[0]['tokens'],device='cuda')[None];y=m(ids).logits;loss=F.cross_entropy(y[:,:-1].reshape(-1,y.shape[-1]),ids[:,1:].reshape(-1));loss.backward()
for h in handles:h.remove()
del y,loss,ids

def comparison(actual,expected,tol):
 x=actual.detach().double();y=expected.detach().double();d=x-y;e={'relative_l2':float(d.norm()/y.norm().clamp_min(1e-20)),'max_abs':float(d.abs().max())};e['allclose']=bool(torch.allclose(x,y,atol=tol['atol'],rtol=tol['rtol']));e['pass']=e['allclose'] and e['relative_l2']<=tol['relative_l2'];return e

def reference(module,hidden,params):
 assert module.d_inner==module.d_ssm and not module.D_has_hdim
 q=F.linear(hidden,params['in_proj.weight'],params.get('in_proj.bias'));z,raw,dt=torch.split(q,[module.d_ssm,module.d_ssm+2*module.ngroups*module.d_state,module.nheads],-1)
 conv=F.conv1d(raw.transpose(1,2),params['conv1d.weight'],params.get('conv1d.bias'),padding=module.d_conv-1,groups=raw.shape[-1])[:,:,:hidden.shape[1]].transpose(1,2);conv=F.silu(conv);x,B,C=torch.split(conv,[module.d_ssm,module.ngroups*module.d_state,module.ngroups*module.d_state],-1);b,t,_=x.shape;h=module.nheads;n=module.d_state;pp=module.headdim;x=x.reshape(b,t,h,pp);B=B.reshape(b,t,module.ngroups,n).repeat_interleave(h//module.ngroups,2);C=C.reshape(b,t,module.ngroups,n).repeat_interleave(h//module.ngroups,2);dt=F.softplus(dt+params['dt_bias']);A=-params['A_log'].exp();s=torch.zeros(b,h,pp,n,device=hidden.device,dtype=torch.float64);ys=[]
 for i in range(t):s=s*torch.exp(dt[:,i]*A)[...,None,None]+dt[:,i,:,None,None]*x[:,i,:,:,None]*B[:,i,:,None,:];ys.append((s*C[:,i,:,None,:]).sum(-1)+x[:,i]*params['D'][None,:,None])
 value=torch.stack(ys,1).reshape(b,t,-1)
 if module.rmsnorm:
  if not module.norm_before_gate:value=value*F.silu(z)
  value=value.reshape(b,t,module.ngroups,-1);value=value*torch.rsqrt(value.square().mean(-1,keepdim=True)+module.norm.eps);value=value.reshape(b,t,-1)*params['norm.weight']
  if module.norm_before_gate:value=value*F.silu(z)
 else:value=value*F.silu(z)
 return F.linear(value,params['out_proj.weight'],params.get('out_proj.bias'))

cases=[]
for i in layers:
 exclusivity();mix=m.backbone.layers[i].mixer;params={k:v.detach().double().requires_grad_(True) for k,v in mix.named_parameters()};hidden=data[i]['input'].double().requires_grad_(True);row={'layer':i,'max_abs_A':float(mix.A_log.detach().exp().max())}
 try:
  expected=reference(mix,hidden,params)
  with torch.no_grad():actual=mix(data[i]['input'])
  row['output']=comparison(actual,expected,cfg['forward_tolerance']);grads=torch.autograd.grad((expected*data[i]['output_gradient'].double()).sum(),[hidden,*params.values()]);row['input_gradient']=comparison(data[i]['input_gradient'],grads[0],cfg['gradient_tolerance']);row['parameters']={key:comparison(p.grad,g,cfg['gradient_tolerance']) for (key,p),g in zip(mix.named_parameters(),grads[1:])};row['wrong_gradient_negative']=comparison(data[i]['input_gradient'].roll(1,-1),grads[0],cfg['gradient_tolerance']);row['status']='pass' if row['output']['pass'] and row['input_gradient']['pass'] and all(v['pass'] for v in row['parameters'].values()) and not row['wrong_gradient_negative']['pass'] else 'fail'
 except Exception as exc:row.update(status='error',error=repr(exc),traceback=traceback.format_exc())
 cases.append(row);write(out/'cases.json',cases);print(a.model,i,row['status'],row.get('parameters',{}),flush=True);del params,hidden,expected;gc.collect();torch.cuda.empty_cache()
all_pass=all(r['status']=='pass' for r in cases)
if all_pass and not a.no_recalibrate:
 m.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();before=time.perf_counter();orders=compute_grad_weight_head_orders(m,list(enumerate(layer.mixer for layer in m.backbone.layers)),[torch.tensor(r['tokens']) for r in rows],'cuda');torch.cuda.synchronize();elapsed=time.perf_counter()-before;old=json.loads((ROOT/('results/private/benchmark-'+('130' if '130' in a.model else '370')+'-final/calibration.json')).read_text());changes=[]
 for i,(order,previous) in enumerate(zip(orders,old['orders'])):
  current=order.tolist();changes.append({'layer':i,'full_order_equal':current==previous,'retained_h_minus2_equal':set(current[:-2])==set(previous[:-2]),'retained_h_minus3_equal':set(current[:-3])==set(previous[:-3])})
 write(out/'calibration.json',{'orders':[o.tolist() for o in orders],'document_ids':[r['id'] for r in rows],'gradient_path_status':'VERIFIED_NATIVE_PLUS_FP64_MIXER_VJP','calibration_seconds':elapsed,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gradient_calibration_tokens':sum(len(r['tokens'])-1 for r in rows),'training_tokens':0,'mask_comparison_with_historical':changes,'formula':'Original sum |weight * accumulated grad NLL| by head; no optimizer, WikiText train8 only.'})
summary={'status':'PASS' if all_pass else 'FAIL','cases':len(cases),'passed':sum(r['status']=='pass' for r in cases),'native_gradient_qualified_for_fresh_calibration':all_pass,'fresh_calibration_performed':all_pass and not a.no_recalibrate,'wall_seconds':time.perf_counter()-start,'note':'Native production backward, real activation/adjoint, independent complete FP64 mixer. Wrong input-gradient permutation must fail. No state recovery experiment.'};write(out/'summary.json',summary);seal(out);print(summary);raise SystemExit(0 if all_pass else 1)
