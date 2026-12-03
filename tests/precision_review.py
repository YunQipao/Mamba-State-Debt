"""Independent differentiable FP64 recurrence vs native Triton, forward and backward."""
import argparse,json,math,os,time,traceback,subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
import mamba_ssm.ops.triton.ssd_combined as combined
import mamba_ssm.ops.triton.ssd_chunk_state as state
import mamba_ssm.ops.triton.ssd_chunk_scan as scan
from review_provenance import ROOT,capture,write,seal
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/precision-review.json');p.add_argument('--output',required=True);p.add_argument('--mode',choices=['forward','gradient'],required=True);a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
if out.exists():raise RuntimeError('Use a fresh directory; failures must be preserved')
out.mkdir(parents=True);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert os.environ.get('TRITON_F32_DEFAULT')=='ieee'
_ownership_probe=torch.empty(1,device='cuda');torch.cuda.synchronize()
write(out/'provenance.json',capture({**cfg,**vars(a)},files=[a.config]))
import ssd_precision_cuda as fixed
# Numerical operator tests do not search performance configurations.
from triton.runtime.autotuner import Autotuner
import mamba_ssm.ops.triton.ssd_state_passing as passing
import mamba_ssm.ops.triton.ssd_bmm as bmm
tuning={};seen=set()
for module in [combined,state,scan,fixed,passing,bmm]:
 for name,value in vars(module).items():
  if isinstance(value,Autotuner) and id(value) not in seen:
   seen.add(id(value));chosen=min(value.configs,key=lambda c:math.prod(v for k,v in c.kwargs.items() if k.startswith('BLOCK_SIZE') and isinstance(v,int)))
   value.configs=[chosen];tuning[module.__name__+'.'+name]={'kwargs':chosen.kwargs,'num_warps':chosen.num_warps,'num_stages':chosen.num_stages}
write(out/'operator-configs.json',tuning)
bindings=[(combined,n) for n in ['_chunk_cumsum_fwd','_chunk_state_fwd','_chunk_scan_fwd']]+[(state,n) for n in ['_chunk_cumsum_fwd','_chunk_state_fwd']]+[(scan,'_chunk_scan_fwd')]
original={(m.__name__,n):getattr(m,n) for m,n in bindings}
def rounded(*args,**kwargs):
 cs,dt=fixed._chunk_cumsum_fwd(*args,**kwargs);return cs.float(),dt

def bind(profile):
 for m,n in bindings:setattr(m,n,original[m.__name__,n] if profile=='official' else (rounded if profile=='rounded_prefix_negative' and n=='_chunk_cumsum_fwd' else getattr(fixed,n)))

def reference(inputs):
 x,dt,A,B,C,D,bias,initial=inputs;b,t,h,p=x.shape;g,n=B.shape[-2:];s=initial;ys=[];step=F.softplus(dt+bias)
 for i in range(t):
  bb=B[:,i].repeat_interleave(h//g,1);cc=C[:,i].repeat_interleave(h//g,1)
  s=s*torch.exp(step[:,i]*A)[...,None,None]+step[:,i,:,None,None]*x[:,i,:,:,None]*bb[:,:,None,:]
  ys.append((s*cc[:,:,None,:]).sum(-1)+x[:,i]*D[None,:,None])
 return torch.stack(ys,1),s

def metrics(actual,expected,tol):
 x=actual.detach().double();y=expected.detach().double();d=x-y;rel=float(d.norm()/y.norm().clamp_min(1e-20));mx=float(d.abs().max());ok=bool(torch.allclose(x,y,atol=tol['atol'],rtol=tol['rtol'])) and rel<=tol['relative_l2'];return {'relative_l2':rel,'max_abs':mx,'allclose':bool(torch.allclose(x,y,atol=tol['atol'],rtol=tol['rtol'])),'pass':ok}

def inputs(t,regime,dtype,groups=1,batch=1):
 h,p,n=24,64,128
 x=torch.randn(batch,t,h,p,device='cuda',dtype=dtype)*.1;dt=torch.randn(batch,t,h,device='cuda',dtype=torch.float32)-3
 A=-torch.exp(torch.linspace(-3,2,h,device='cuda'));B=torch.randn(batch,t,groups,n,device='cuda',dtype=dtype)*.1;C=torch.randn_like(B)*.1;D=torch.randn(h,device='cuda');bias=torch.zeros(h,device='cuda');s=torch.randn(batch,h,p,n,device='cuda')*.1
 if regime=='stiff':
  A[-h//4:]=-2048;dt[:,:,-h//4:]=1
  dt[:,torch.arange(t,device='cuda')%5>=3,-h//4:]=-16
 return [x,dt,A,B,C,D,bias,s]
rows=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
lengths=cfg['lengths'] if a.mode=='forward' else cfg['gradient_lengths']
for t in lengths:
 for regime in (['mild','stiff'] if a.mode=='gradient' or t in [17,257,513] else ['stiff']):
  # Actual Mamba2-130M SSM dimensions; explicit grouped/batch case adds layout coverage.
  groups,batch=(4,2) if a.mode=='forward' and t==257 else (1,1)
  query=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
  if query.returncode or sum(line.strip().isdigit() for line in query.stdout.splitlines())!=1:raise RuntimeError('GPU contention; incomplete evidence preserved')
  base=inputs(t,regime,torch.float32,groups,batch);ref_inputs=[v.double().detach().requires_grad_(a.mode=='gradient') for v in base];ref_y,ref_s=reference(ref_inputs)
  if a.mode=='gradient':
   wy=torch.randn_like(ref_y)/math.sqrt(ref_y.numel());ws=torch.randn_like(ref_s)/math.sqrt(ref_s.numel());ref_grads=torch.autograd.grad((ref_y*wy).sum()+(ref_s*ws).sum(),ref_inputs)
  for profile in cfg['profiles']:
   r={'length':t,'regime':regime,'groups':groups,'batch':batch,'profile':profile,'mode':a.mode}
   try:
    bind(profile);args=[v.detach().clone().requires_grad_(a.mode=='gradient') for v in base];x,dt,A,B,C,D,bias,s=args
    y,final=combined.mamba_chunk_scan_combined(x,dt,A,B,C,cfg['chunk_size'],D=D,dt_bias=bias,initial_states=s,dt_softplus=True,return_final_states=True)
    r['output']=metrics(y,ref_y,cfg['forward_fp32']);r['state']=metrics(final,ref_s,cfg['forward_fp32']);r['forward_pass']=r['output']['pass'] and r['state']['pass']
    if a.mode=='gradient':
     grad=torch.autograd.grad((y*wy.float()).sum()+(final*ws.float()).sum(),args);r['gradients']={name:metrics(g,ref,cfg['gradient_fp32']) for name,g,ref in zip(['x','dt','A','B','C','D','dt_bias','initial_state'],grad,ref_grads)};r['gradient_pass']=all(v['pass'] for v in r['gradients'].values())
    r['status']='pass' if r['forward_pass'] and (a.mode!='gradient' or r['gradient_pass']) else 'fail'
   except Exception as exc:r.update(status='error',error=repr(exc),traceback=traceback.format_exc())
   rows.append(r);write(out/'cases.json',rows);print(t,regime,profile,r['status'],r.get('gradients',{}),flush=True)
  if time.perf_counter()-start>cfg['budget_gpu_hours']*3600:raise RuntimeError('Audit budget exceeded')
  del base,ref_inputs,ref_y,ref_s
bind('official');write(out/'summary.json',{'mode':a.mode,'fp64_cumsum_passed':all(r['status']=='pass' for r in rows if r['profile']=='fp64_cumsum'),'negative_detected':any(r['status']=='fail' for r in rows if r['profile']=='rounded_prefix_negative'),'rows':len(rows),'wall_seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'note':'Official/negative failures are diagnostic records, not hidden or converted to passes.'});seal(out)
