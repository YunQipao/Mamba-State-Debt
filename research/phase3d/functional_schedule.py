"""EXPERIMENTAL differentiable width schedule; not accepted until its own gates.

Existing Freeze mechanism only, dense carried states, no checkpoint/recovery.
Inactive Conv AND SSM freeze; differs from Phase3A full Conv-history policy.
Never use inference cache in autograd. This file is preparation, not a result.
"""
import torch
from torch.nn import functional as F
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
from mamba_ssm.ops.triton.layer_norm import layer_norm_fn,RMSNorm
from mamba2_permutation_utils import get_mamba2_layout,make_head_index

class FunctionalSchedule:
 def __init__(self,model,orders,widths):
  self.model=model;self.layouts={}
  for fraction in widths:
   layouts=[]
   for i,layer in enumerate(model.backbone.layers):
    m=layer.mixer;layout=get_mamba2_layout(m);assert m.ngroups==1 and m.rmsnorm and not layout['d_mlp'] and layer.mlp is None
    heads=torch.tensor(sorted(orders[i][:round(m.nheads*fraction)]),device=m.A_log.device)
    features=make_head_index(heads,m.headdim);bc=torch.arange(m.d_ssm,m.d_ssm+2*m.d_state,device=heads.device)
    conv_ids=torch.cat((features,bc));inrows=torch.cat((features+layout['in_proj']['z'][0],features+layout['in_proj']['x'][0],
     torch.arange(*layout['in_proj']['B'],device=heads.device),torch.arange(*layout['in_proj']['C'],device=heads.device),heads+layout['in_proj']['dt'][0]))
    layouts.append({'heads':heads,'features':features,'conv_ids':conv_ids,'inrows':inrows,
     'in_weight':m.in_proj.base.weight.index_select(0,inrows).detach().contiguous(),
     'out_weight':m.out_proj.base.weight.index_select(1,features).detach().contiguous()})
   self.layouts[fraction]=layouts
 def mixer(self,m,x,layout,state):
  h,f,cid,rows=[layout[k] for k in ('heads','features','conv_ids','inrows')];b,l,_=x.shape;width=f.numel();p=m.headdim;n=m.d_state
  zxbcdt=F.linear(x,layout['in_weight'])+m.in_proj.scale*F.linear(F.linear(x,m.in_proj.a),m.in_proj.b.index_select(0,rows))
  if m.in_proj.bias is not None:zxbcdt=zxbcdt+m.in_proj.bias.index_select(0,rows)
  z,raw,dt=zxbcdt.split((width,width+2*n,h.numel()),-1)
  if state is None:
   cv=x.new_zeros(b,m.d_ssm+2*n,m.d_conv);ss=x.new_zeros(b,m.nheads,p,n)
  else:cv,ss=state
  joined=torch.cat((cv.index_select(1,cid),raw.transpose(1,2)),-1).contiguous()
  conv=causal_conv1d_fn(joined,m.conv1d.weight[cid,0].contiguous(),m.conv1d.bias.index_select(0,cid),activation=m.activation)[:,:,m.d_conv:].transpose(1,2)
  xx,bb,cc=conv.split((width,n,n),-1)
  yy,end=mamba_chunk_scan_combined(xx.reshape(b,l,-1,p).contiguous(),dt.contiguous(),-m.A_log.index_select(0,h).float().exp(),
   bb.reshape(b,l,1,n).contiguous(),cc.reshape(b,l,1,n).contiguous(),chunk_size=256,D=m.D.index_select(0,h),
   dt_bias=m.dt_bias.index_select(0,h),dt_softplus=True,initial_states=ss.index_select(1,h).contiguous(),return_final_states=True)
  yy=rmsnorm_fn(yy.flatten(-2),m.norm.weight.index_select(0,f),None,z=z,eps=m.norm.eps,group_size=width,norm_before_gate=m.norm_before_gate)
  out=F.linear(yy,layout['out_weight'],m.out_proj.bias)+m.out_proj.scale*F.linear(F.linear(yy,m.out_proj.a.index_select(1,f)),m.out_proj.b)
  return out,(cv.index_copy(1,cid,joined[:,:,-m.d_conv:]),ss.index_copy(1,h,end))
 def chunk(self,ids,fraction,states=None):
  hidden=self.model.backbone.embedding(ids);residual=None;new=[]
  for i,layer in enumerate(self.model.backbone.layers):
   if layer.fused_add_norm:
    hidden,residual=layer_norm_fn(hidden,layer.norm.weight,layer.norm.bias,residual=residual,prenorm=True,
     residual_in_fp32=layer.residual_in_fp32,eps=layer.norm.eps,is_rms_norm=isinstance(layer.norm,RMSNorm))
   else:
    residual=hidden+residual if residual is not None else hidden;hidden=layer.norm(residual.to(layer.norm.weight.dtype))
    if layer.residual_in_fp32:residual=residual.float()
   hidden,state=self.mixer(layer.mixer,hidden,self.layouts[fraction][i],None if states is None else states[i]);new.append(state)
  norm=self.model.backbone.norm_f
  if self.model.backbone.fused_add_norm:
   hidden=layer_norm_fn(hidden,norm.weight,norm.bias,residual=residual,prenorm=False,
    residual_in_fp32=self.model.backbone.residual_in_fp32,eps=norm.eps,is_rms_norm=isinstance(norm,RMSNorm))
  else:hidden=norm((hidden+residual).to(norm.weight.dtype))
  return self.model.lm_head(hidden),new
 def __call__(self,ids,schedule):
  assert sum(length for length,_ in schedule)==ids.shape[1]
  states=None;outputs=[];offset=0
  for length,fraction in schedule:
   if length==0:continue
   y,states=self.chunk(ids[:,offset:offset+length],fraction,states);outputs.append(y);offset+=length
  return torch.cat(outputs,1),states
