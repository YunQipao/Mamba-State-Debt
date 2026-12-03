"""Fixed-width Mamba2 adapter, reviewed from elasticMamba M1.

No dynamic width or State Debt method. Uses official CUDA conv/scan/update.
Projection and conv remain full; gathered SSM heads and output columns shrink.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.ops.triton.layernorm_gated import rms_norm_ref, rmsnorm_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from mamba2_permutation_utils import get_mamba2_layout, make_head_index

class ElasticMamba2HeadBlock(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        for name in ['d_model','d_state','d_conv','expand','d_inner','d_ssm','headdim','nheads','ngroups','D_has_hdim','rmsnorm','norm_before_gate','chunk_size','activation','layer_idx']:
            setattr(self,name,getattr(mixer,name))
        for name in ['in_proj','conv1d','out_proj']:
            setattr(self,name,copy.deepcopy(getattr(mixer,name)))
        for name in ['dt_bias','A_log','D']:
            setattr(self,name,nn.Parameter(getattr(mixer,name).detach().clone()))
        self.norm=copy.deepcopy(mixer.norm) if self.rmsnorm else None
        self.layout=get_mamba2_layout(mixer)
        if self.layout['d_mlp'] != 0: raise ValueError('d_mlp=0 required')
        if tuple(mixer.dt_limit)!=(0.0,float('inf')): raise ValueError('nondefault dt_limit unsupported by official step')
        if self.D_has_hdim: raise ValueError('official step D_has_hdim unsupported in this adapter')
        self.register_buffer('default_active_head_indices',None,persistent=False)
        self.register_buffer('_all_heads',torch.arange(self.nheads,device=self.in_proj.weight.device),persistent=False)
        self._default_head_ids=tuple(range(self.nheads))
        self._bound_heads=None
        self.act=nn.SiLU()
        for name in ['use_mem_eff_path','dt_limit','process_group','sequence_parallel']:
            setattr(self,name,getattr(mixer,name))
    @classmethod
    def from_mamba2(cls,mixer): return cls(mixer)
    def set_active_head_indices(self,heads):
        h=self._resolve_active_head_indices(heads,self.in_proj.weight.device) if heads is not None else self._all_heads
        self.default_active_head_indices=h.detach().clone()
        self._default_head_ids=tuple(h.tolist())
    def _canonical_full(self,h):
        if h is self._all_heads: return True
        if h is self.default_active_head_indices: return self._default_head_ids==tuple(range(self.nheads))
        return h.numel()==self.nheads and torch.equal(h,self._all_heads)
    def _resolve_active_head_indices(self,heads,device):
        if heads is self._all_heads or (heads is not None and heads is self.default_active_head_indices): return heads
        if heads is None:
            return self._all_heads if self.default_active_head_indices is None else self.default_active_head_indices
        h=torch.as_tensor(heads,device=device,dtype=torch.long)
        if h.ndim!=1 or not 1<=h.numel()<=self.nheads: raise ValueError('invalid head count')
        if h.min()<0 or h.max()>=self.nheads: raise ValueError('head out of range')
        if h.unique().numel()!=h.numel(): raise ValueError('head duplicates')
        return h
    def allocate_inference_cache(self,batch_size,max_seqlen,dtype=None,device=None,**kwargs):
        device=self.in_proj.weight.device if device is None else device
        dtype=self.in_proj.weight.dtype if dtype is None else dtype
        return (torch.zeros(batch_size,self.d_ssm+2*self.ngroups*self.d_state,self.d_conv,device=device,dtype=dtype),
                torch.zeros(batch_size,self.nheads,self.headdim,self.d_state,device=device,dtype=dtype))
    def _project(self,u,h):
        z,x,b,c,dt=[u.new_empty(0)]*5
        q=self.in_proj(u); f=make_head_index(h,self.headdim)
        vals={k:q[...,a:b] for k,(a,b) in self.layout['in_proj'].items()}
        return vals['z'][...,f],vals['x'],vals['B'],vals['C'],vals['dt'][...,h],f
    def _bc(self,bc,h):
        # One B/C group per selected head preserves original group identity.
        if self.ngroups==1:
            return bc.reshape(*bc.shape[:-1],1,self.d_state)
        g=h//(self.nheads//self.ngroups)
        return bc.reshape(*bc.shape[:-1],self.ngroups,self.d_state).index_select(-2,g).contiguous()
    def _finish(self,y,z,f):
        y=y.to(z.dtype)
        if self.rmsnorm:
            if self.ngroups==1:
                y=rmsnorm_fn(y,self.norm.weight[f],None,z=z,eps=self.norm.eps,group_size=f.numel(),norm_before_gate=self.norm_before_gate)
            else:
                # Normalize only within each original B/C group, never regroup
                # non-contiguous selected heads by their new packed position.
                group=f//(self.d_ssm//self.ngroups); out=torch.empty_like(y)
                for g in group.unique():
                    idx=torch.where(group==g)[0]
                    out[...,idx]=rms_norm_ref(y[...,idx],self.norm.weight[f[idx]],None,z=z[...,idx],eps=self.norm.eps,group_size=idx.numel(),norm_before_gate=self.norm_before_gate,upcast=True)
                y=out
        else: y=y*F.silu(z)
        return F.linear(y,self.out_proj.weight[:,f],self.out_proj.bias)
    def _validate_cache(self,u,conv,ssm):
        shapes=((u.shape[0],self.d_ssm+2*self.ngroups*self.d_state,self.d_conv),(u.shape[0],self.nheads,self.headdim,self.d_state))
        if tuple(conv.shape)!=shapes[0] or tuple(ssm.shape)!=shapes[1]: raise ValueError('cache layout/batch mismatch')
        if conv.device!=u.device or ssm.device!=u.device or conv.dtype!=u.dtype or ssm.dtype!=u.dtype: raise ValueError('cache device/dtype mismatch')
    def _get_states_from_cache(self,inference_params,batch_size,initialize_states=False):
        cache=inference_params.key_value_memory_dict[self.layer_idx]
        if initialize_states:
            for state in cache: state.zero_()
        return cache
    @torch.no_grad()
    def step(self,u,conv_state,ssm_state,active_head_indices=None):
        if u.ndim==2: u=u[:,None]
        if u.ndim!=3 or u.shape[1]!=1: raise ValueError('step needs exactly one token')
        self._validate_cache(u,conv_state,ssm_state)
        h=self._resolve_active_head_indices(active_head_indices,u.device)
        if self._canonical_full(h):
            return Mamba2.step(self,u,conv_state,ssm_state)[0]
        z,x,b,c,dt,f=self._project(u,h)
        raw=torch.cat([x,b,c],-1)[:,0].contiguous()
        bc=causal_conv1d_update(raw,conv_state,self.conv1d.weight[:,0].contiguous(),self.conv1d.bias,self.activation)
        x,b,c=torch.split(bc,[self.d_ssm,self.ngroups*self.d_state,self.ngroups*self.d_state],-1)
        state=ssm_state.index_select(1,h).contiguous()
        a=repeat(-self.A_log[h].float().exp(),'h -> h p n',p=self.headdim,n=self.d_state)
        y=selective_state_update(state,x[:,f].reshape(u.shape[0],h.numel(),self.headdim).contiguous(),repeat(dt[:,0],'b h -> b h p',p=self.headdim).contiguous(),a,self._bc(b,h),self._bc(c,h),repeat(self.D[h],'h -> h p',p=self.headdim).contiguous(),z=None,dt_bias=repeat(self.dt_bias[h],'h -> h p',p=self.headdim).contiguous(),dt_softplus=True)
        ssm_state.index_copy_(1,h,state)
        return self._finish(y.reshape(u.shape[0],1,-1),z,f)
    def forward(self,u,seqlen=None,seq_idx=None,cu_seqlens=None,inference_params=None,active_head_indices=None,**kwargs):
        if seqlen is not None or seq_idx is not None or cu_seqlens is not None: raise NotImplementedError('standard batch only')
        h=self._resolve_active_head_indices(active_head_indices,u.device)
        cache=None
        if inference_params is not None:
            if self.layer_idx is None: raise ValueError('layer_idx required')
            if inference_params.batch_size_offset!=0: raise NotImplementedError('nonzero batch offset')
            if self.layer_idx not in inference_params.key_value_memory_dict:
                if inference_params.seqlen_offset!=0: raise ValueError('decode without prefill')
                inference_params.key_value_memory_dict[self.layer_idx]=self.allocate_inference_cache(u.shape[0],inference_params.max_seqlen)
            cache=inference_params.key_value_memory_dict[self.layer_idx]
            self._validate_cache(u,*cache)
            # Fixed-width contract attached to the cache owner; no width switching.
            bindings=getattr(inference_params,'fixed_head_bindings',{})
            ids=tuple(range(self.nheads)) if h is self._all_heads else (self._default_head_ids if h is self.default_active_head_indices else tuple(h.tolist()))
            if inference_params.seqlen_offset==0: bindings[self.layer_idx]=ids
            elif bindings.get(self.layer_idx)!=ids: raise ValueError('fixed active set changed')
            inference_params.fixed_head_bindings=bindings
            if inference_params.seqlen_offset>0: return self.step(u,*cache,h)
            for state in cache: state.zero_()
        if self._canonical_full(h):
            return Mamba2.forward(self,u,inference_params=inference_params)
        z,x,b,c,dt,f=self._project(u,h)
        raw=torch.cat([x,b,c],-1).transpose(1,2).contiguous()
        if cache is not None: cache[0].copy_(F.pad(raw,(self.d_conv-raw.shape[-1],0)))
        bc=causal_conv1d_fn(raw,self.conv1d.weight[:,0].contiguous(),self.conv1d.bias,activation=self.activation).transpose(1,2)
        x,b,c=torch.split(bc,[self.d_ssm,self.ngroups*self.d_state,self.ngroups*self.d_state],-1)
        result=mamba_chunk_scan_combined(x[...,f].reshape(u.shape[0],u.shape[1],h.numel(),self.headdim).contiguous(),dt.contiguous(),-self.A_log[h].float().exp(),self._bc(b,h),self._bc(c,h),chunk_size=self.chunk_size,D=self.D[h],z=None,dt_bias=self.dt_bias[h],dt_softplus=True,return_final_states=cache is not None)
        if cache is not None:
            y,state=result; cache[1].index_copy_(1,h,state.to(cache[1].dtype))
        else: y=result
        return self._finish(y.reshape(u.shape[0],u.shape[1],-1),z,f)
