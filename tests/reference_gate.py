"""Independent FP64 equation reference vs real CUDA conv/state update."""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from mamba_ssm.modules.mamba2 import Mamba2
from causal_conv1d import causal_conv1d_update
from runtime import write_json,provenance,assert_close
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); torch.manual_seed(5); torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
write_json(out/'provenance.json',provenance(vars(a))); rows=[]
for groups,norm in [(1,True),(4,True),(1,False),(4,False)]:
    m=Mamba2(d_model=256,d_state=64,headdim=32,ngroups=groups,rmsnorm=norm,layer_idx=0,device='cuda',dtype=torch.float32).eval(); c,s=m.allocate_inference_cache(2,9); rc=c.double(); rs=s.double(); xs=torch.randn(2,9,256,device='cuda'); errs=[]
    for token in xs.split(1,1):
        q=F.linear(token[:,0].double(),m.in_proj.weight.double(),None if m.in_proj.bias is None else m.in_proj.bias.double()); z,raw,dt=torch.split(q,[m.d_ssm,m.d_ssm+2*groups*m.d_state,m.nheads],-1)
        rc=torch.cat([rc[:,:,1:],raw[:,:,None]],-1); conv=(rc*m.conv1d.weight[:,0].double()[None]).sum(-1)
        if m.conv1d.bias is not None:conv+=m.conv1d.bias.double()
        conv=F.silu(conv); x,B,C=torch.split(conv,[m.d_ssm,groups*m.d_state,groups*m.d_state],-1); x=x.reshape(2,m.nheads,m.headdim); B=B.reshape(2,groups,m.d_state).repeat_interleave(m.nheads//groups,1); C=C.reshape(2,groups,m.d_state).repeat_interleave(m.nheads//groups,1); dt=F.softplus(dt+m.dt_bias.double()); alpha=torch.exp(dt*(-m.A_log.double().exp())[None]); rs=rs*alpha[:,:,None,None]+dt[:,:,None,None]*x[:,:,:,None]*B[:,:,None,:]
        y=(rs*C[:,:,None,:]).sum(-1)+m.D.double()[None,:,None]*x; y=y.reshape(2,-1)
        if norm:
            if not m.norm_before_gate:y=y*F.silu(z)
            y=y.reshape(2,groups,-1); y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+m.norm.eps); y=y.reshape(2,-1)*m.norm.weight.double()
            if m.norm_before_gate:y=y*F.silu(z)
        else:y=y*F.silu(z)
        ref=F.linear(y,m.out_proj.weight.double(),None if m.out_proj.bias is None else m.out_proj.bias.double())[:,None]
        actual,_,_=m.step(token,c,s); tol={'atol':0.0002,'rtol':0.0002,'relative_l2':0.00002}; errs.append({'output':assert_close(actual,ref,tol),'conv':assert_close(c,rc,tol),'ssm':assert_close(s,rs,tol)})
    rows.append({'groups':groups,'rmsnorm':norm,'status':'pass','steps':errs})
write_json(out/'summary.json',{'status':'PASS','rows':rows,'reference':'independent FP64 equations, full projection and conv; compared with official native Mamba2.step CUDA kernels'})
