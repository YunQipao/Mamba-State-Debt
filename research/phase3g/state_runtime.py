"""Fixed subspaces after Conv/SiLU; CUDA recurrence and explicit state coordinate maps."""
import types,copy
from common import *
from phase3b0r_packed import PackedMixer
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.utils.generation import InferenceParams

class StateTier(PackedMixer):
 def __init__(self,m,q=None,heads=None):
  super().__init__(m,list(range(m.nheads)) if heads is None else heads,True);self.original_state_dim=m.d_state;self.original_nheads=m.nheads;self.register_buffer('q',q);self.d_state=m.d_state if q is None else q.shape[-1]
  if self.nheads==m.nheads:
   self.in_weight=m.in_proj.weight.detach();self.in_bias=m.in_proj.bias;self.conv_weight=m.conv1d.weight[:,0].detach();self.conv_bias=m.conv1d.bias;self.out_weight=m.out_proj.weight.detach();self.norm_weight=m.norm.weight.detach();self.D=m.D.detach();self.dt_bias=m.dt_bias.detach()
 def share_q(self,q):
  result=copy.copy(self);result._buffers=self._buffers.copy();result.q=q;result.d_state=self.original_state_dim if q is None else q.shape[-1];return result
 def _split_conv(self,values):
  x,b,c=values.split((self.conv_width,self.bc,self.bc),-1);b=b.reshape(*b.shape[:-1],self.groups,self.original_state_dim);c=c.reshape(*c.shape[:-1],self.groups,self.original_state_dim)
  if self.q is not None:b=b@self.q;c=c@self.q
  return x[...,:self.width].reshape(*x.shape[:-1],self.nheads,self.headdim),b,c
 def scan(self,hidden,conv,state):
  z,raw,dt=self._project(hidden);history=torch.cat((conv,raw.transpose(1,2)),dim=-1).contiguous();values=causal_conv1d_fn(history,self.conv_weight,self.conv_bias,activation=self.activation)[...,self.d_conv:].transpose(1,2);conv.copy_(history[...,-self.d_conv:]);x,b,c=self._split_conv(values)
  y,end=mamba_chunk_scan_combined(x.contiguous(),dt.contiguous(),self.A,b.contiguous(),c.contiguous(),chunk_size=256,D=self.D,dt_bias=self.dt_bias,dt_softplus=True,initial_states=state.contiguous(),return_final_states=True);state.copy_(end);return self._readout(y.flatten(-2),z)

class StateSession:
 def __init__(self,tiers,batch=1,capacity=4096):
  self.tiers=tiers;self.params=InferenceParams(capacity,batch);self.params.state_session=self;self.trace=None
 @property
 def cache(self):return self.params.key_value_memory_dict
 @property
 def offset(self):return self.params.seqlen_offset
 def branch(self):
  r=StateSession(self.tiers,self.params.max_batch_size,self.params.max_seqlen);r.params.seqlen_offset=self.offset;r.params.key_value_memory_dict={i:tuple(t.clone() for t in p) for i,p in self.cache.items()};return r
 def feed(self,model,ids):
  y=model(ids,inference_params=self.params).logits;self.params.seqlen_offset+=ids.shape[1];return y

def attach_state(master):
 model=copy.deepcopy(master)
 for i,l in enumerate(model.backbone.layers):
  m=l.mixer;m._state_original_forward=m.forward
  def forward(self,hidden,*,inference_params=None,**kw):
   s=getattr(inference_params,'state_session',None)
   if s is None:return self._state_original_forward(hidden,inference_params=inference_params,**kw)
   tier=s.tiers[self.layer_idx]
   if s.trace is not None:s.trace.setdefault(self.layer_idx,[]).append(hidden.detach().clone())
   if self.layer_idx not in s.cache:s.cache[self.layer_idx]=tier.allocate(hidden)
   return tier.step(hidden,*s.cache[self.layer_idx]) if hidden.shape[1]==1 and s.offset else tier.scan(hidden,*s.cache[self.layer_idx])
  m.forward=types.MethodType(forward,m)
 return model

def make_tiers(model,qs=None,heads=None):return [StateTier(l.mixer,None if qs is None else qs[i],None if heads is None else heads[i]) for i,l in enumerate(model.backbone.layers)]
def cache_bytes(s):return sum(t.numel()*t.element_size() for p in s.cache.values() for t in p)
def transform(session,tiers):
 """Explicit projected state; dormant complement is not silently retained."""
 result=StateSession(tiers,session.params.max_batch_size,session.params.max_seqlen);result.params.seqlen_offset=session.offset
 for i,(before,after) in enumerate(zip(session.tiers,tiers)):
  conv,state=session.cache[i];oldq=before.q;newq=after.q
  expanded=state if oldq is None else state@oldq.T
  if before.nheads!=before.original_nheads:
   full=expanded.new_zeros(expanded.shape[0],before.original_nheads,before.headdim,before.original_state_dim);full[:,before.head_ids]=expanded;expanded=full
  if after.nheads!=after.original_nheads:expanded=expanded[:,after.head_ids]
  reduced=expanded if newq is None else expanded@newq
  # Full x/B/C Conv history is preserved but reordered for Head controls.
  fullconv=conv if before.nheads==before.original_nheads else conv.index_select(1,torch.argsort(before.conv_ids))
  result.cache[i]=(fullconv.index_select(1,after.conv_ids).clone(),reduced.contiguous().clone())
 return result

def local_replay(model,checkpoint,trace,fulltiers,tail=None):
 result=checkpoint.branch();result.tiers=fulltiers
 for i,tier in enumerate(fulltiers):
  hidden=torch.cat(trace[i],dim=1)
  if tail is not None and hidden.shape[1]>tail:
   warm=hidden[:,-tail-tier.d_conv+1:-tail];c,s=tier.allocate(hidden);tier.scan(warm,c,s);s.zero_();result.cache[i]=(c,s);hidden=hidden[:,-tail:]
  tier.scan(hidden,*result.cache[i])
 result.params.seqlen_offset=checkpoint.offset+len(torch.cat(trace[0],dim=1)[0]);return result
