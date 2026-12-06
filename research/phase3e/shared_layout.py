"""One full parameter storage, legal prefix views, no tier projection/conv copies.

Segmented Mamba2 projection prevents a single narrow contiguous row slice. This
prototype explicitly pays four linear and two convolution calls for a narrow tier.
Full uses the accepted one-linear/one-convolution Packed path. No custom kernel.
"""
from common import *
from torch.nn import functional as F
from phase3b0r_packed import PackedMixer,PackedSession,attach,pack_model,narrow_cache,widen_cache
from phase3b0r_packed import causal_conv1d_fn,causal_conv1d_update,mamba_chunk_scan_combined
from mamba2_permutation_utils import permute_mamba2_heads_

class SharedMixer(PackedMixer):
 def __init__(self,m,k):
  nn.Module.__init__(self);assert m.ngroups==1 and m.d_ssm==m.d_inner
  self.groups=m.ngroups;self.headdim=m.headdim;self.d_state=m.d_state;self.d_conv=m.d_conv;self.nheads=k;self.width=k*m.headdim;self.conv_width=self.width;self.bc=m.ngroups*m.d_state
  self.activation=m.activation;self.chunk_size=m.chunk_size;self.norm_before_gate=m.norm_before_gate;self.eps=m.norm.eps if m.rmsnorm else None;self.full_width=m.d_ssm;self.is_full=k==m.nheads
  def reg(n,t):self.register_buffer(n,None if t is None else t.detach())
  reg('in_weight',m.in_proj.weight);reg('in_bias',m.in_proj.bias);reg('out_weight',m.out_proj.weight[:,:self.width]);reg('out_bias',m.out_proj.bias)
  reg('conv_weight',m.conv1d.weight[:,0]);reg('conv_bias',m.conv1d.bias);reg('norm_weight',m.norm.weight[:self.width] if m.rmsnorm else None)
  reg('dt_bias',m.dt_bias[:k]);reg('D',m.D[:k]);reg('A',-torch.exp(m.A_log[:k].float()))
  reg('head_ids',torch.arange(k,device=m.D.device));reg('conv_ids',torch.cat((torch.arange(self.width,device=m.D.device),torch.arange(m.d_ssm,m.d_ssm+2*self.bc,device=m.D.device))))
 def _project(self,h):
  if self.is_full:return super()._project(h)
  full=self.full_width;w=self.width;b=self.bc
  def lin(lo,hi):return F.linear(h,self.in_weight[lo:hi],None if self.in_bias is None else self.in_bias[lo:hi])
  z=lin(0,w);x=lin(full,full+w);bc=lin(2*full,2*full+2*b);dt=lin(2*full+2*b,2*full+2*b+self.nheads)
  return z,torch.cat((x,bc),-1),dt
 def _conv_weights(self):
  w=self.width;f=self.full_width
  return [(0,w,self.conv_weight[:w],None if self.conv_bias is None else self.conv_bias[:w]),(w,w+2*self.bc,self.conv_weight[f:],None if self.conv_bias is None else self.conv_bias[f:])]
 def prefill(self,hidden,conv,state):
  if self.is_full:return super().prefill(hidden,conv,state)
  z,raw,dt=self._project(hidden);raw=raw.transpose(1,2).contiguous();conv.copy_(F.pad(raw,(self.d_conv-raw.shape[-1],0)))
  seq=torch.cat([causal_conv1d_fn(raw[:,lo:hi].contiguous(),w,b,activation=self.activation) for lo,hi,w,b in self._conv_weights()],1).transpose(1,2)
  x,b,c=self._split_conv(seq);y,end=mamba_chunk_scan_combined(x.contiguous(),dt.contiguous(),self.A,b.contiguous(),c.contiguous(),chunk_size=self.chunk_size,D=self.D,dt_bias=self.dt_bias,dt_softplus=True,return_final_states=True);state.copy_(end)
  return self._readout(y.flatten(-2),z)
 def step(self,hidden,conv,state):
  if self.is_full:return super().step(hidden,conv,state)
  from phase3b0r_packed import selective_state_update
  z,raw,dt=self._project(hidden[:,0]);seq=torch.cat([causal_conv1d_update(raw[:,lo:hi],conv[:,lo:hi],w,b,self.activation) for lo,hi,w,b in self._conv_weights()],-1)
  x,b,c=self._split_conv(seq);y=selective_state_update(state,x,dt.unsqueeze(-1).expand(-1,-1,self.headdim),self.A[:,None,None].expand(-1,self.headdim,self.d_state),b,c,self.D[:,None].expand(-1,self.headdim),dt_bias=self.dt_bias[:,None].expand(-1,self.headdim),dt_softplus=True)
  return self._readout(y.flatten(-2),z).unsqueeze(1)

def reorder(model,rankings):
 for i,l in enumerate(model.backbone.layers):permute_mamba2_heads_(l.mixer,torch.tensor(rankings[i],device='cuda'))
 return model

def bind(model,counts):
 for i,l in enumerate(model.backbone.layers):l.mixer.packed=SharedMixer(l.mixer,counts[i])

def storage_report(model):
 params=list(model.parameters());all_tensors=params+list(model.buffers());unique=unique_bytes(all_tensors)
 return {'parameter_unique_storage_bytes':unique_bytes(params),'all_unique_storage_bytes':unique,'additional_buffer_unique_storage_bytes':unique-unique_bytes(params),
 'views':[{'layer':i,'out_shape':list(l.mixer.packed.out_weight.shape),'out_stride':list(l.mixer.packed.out_weight.stride()),'out_alias':l.mixer.packed.out_weight.untyped_storage().data_ptr()==l.mixer.out_proj.weight.untyped_storage().data_ptr(),'in_alias':l.mixer.packed.in_weight.untyped_storage().data_ptr()==l.mixer.in_proj.weight.untyped_storage().data_ptr(),'conv_alias':l.mixer.packed.conv_weight.untyped_storage().data_ptr()==l.mixer.conv1d.weight.untyped_storage().data_ptr()} for i,l in enumerate(model.backbone.layers)]}
