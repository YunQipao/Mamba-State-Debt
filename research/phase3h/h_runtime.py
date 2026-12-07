"""Existing path controls and truly compact nonuniform ranks; no new pruning method."""
from hcommon import *
from state_runtime import StateTier,StateSession,attach_state,make_tiers,transform,local_replay,cache_bytes
from head_axis_control import HeadStateOnly
from selection import calibration,build,head_selection,allocation
from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
from torch.nn import functional as F

class PathControl(HeadStateOnly):
 def __init__(self,m,heads,mode):
  super().__init__(m,heads,compact=mode!='full-noD');self.mode=mode
  if mode in ('full-noD','selectedD','selectednorm'):
   mask=torch.zeros_like(self.full_D);mask[self.selected]=1;self.full_D=self.full_D*mask
 def _readout(self,y,z):
  if self.mode!='selectednorm':return super()._readout(y,z)
  x=self.full_x;self.full_x=None;term=y.reshape(*y.shape[:-1],self.nheads,self.headdim);v=(x[...,self.selected,:]*self.full_D[self.selected,None]+term).flatten(-2);features=(self.selected[:,None]*self.headdim+torch.arange(self.headdim,device=x.device)).flatten();v=rmsnorm_fn(v,self.norm_weight[features],None,z=z[...,features],eps=self.eps,group_size=self.nheads*self.headdim,norm_before_gate=self.norm_before_gate);return F.linear(v,self.out_weight[:,features],self.out_bias)
 def _readout_full_state(self,y,z):return StateTier._readout(self,y,z)

class DSuppression(StateTier):
 def __init__(self,m,heads):
  super().__init__(m);mask=torch.zeros_like(self.D);mask[heads]=1;self.D=self.D*mask

def selectors(model,kind,count):
 if len(model.backbone.layers)==24 and model.backbone.layers[0].mixer.nheads==24:return head_selection(kind,count)
 assert kind=='gradient','No Joint370M mapping exists; do not extrapolate130M coordinates';order=orders('mamba2-370m');return {i:sorted(order[i][:count]) for i in range(len(model.backbone.layers))}

def plans(model,name,model_name='mamba2-130m'):
 full=make_tiers(model);n=model.backbone.layers[0].mixer.nheads;count=round(n*.75);kind='gradient' if 'gradient' in name else 'joint'
 if name.startswith('head-'):return make_tiers(model,heads=selectors(model,kind,count))
 if name.startswith('stateonly-'):return [HeadStateOnly(l.mixer,selectors(model,kind,count)[i],True) for i,l in enumerate(model.backbone.layers)]
 if name=='full-noD':return [DSuppression(l.mixer,selectors(model,'gradient',count)[i]) for i,l in enumerate(model.backbone.layers)]
 if name in ('joint-selectedD','joint-selectednorm'):return [PathControl(l.mixer,selectors(model,'joint',count)[i],name.removeprefix('joint-')) for i,l in enumerate(model.backbone.layers)]
 if name=='coordinate96':
  if model_name=='mamba2-130m':coords=json.loads((ROOT/'results/phase3g/ghost2-calibration-v1/mappings.json').read_text())['96']['coordinates']
  else:coords=[list(range(96))]*len(full)
  return [t.share_q(torch.eye(128,device='cuda')[:,c]) for t,c in zip(full,coords)]
 if name.startswith('bass'):
  rank=int(name[4:]);base=calibration() if model_name=='mamba2-130m' else torch.load(ROOT/'results/phase3h/basis-370-v1/bases.pt',weights_only=False,map_location='cpu');return [t.share_q(q[:,:rank].to('cuda')) for t,q in zip(full,base['q_dt'])]
 raise ValueError(name)

class CompactScanWorkspace(StateTier):
 """Compact persistent cache, native128 transient scan workspace; exact zero padding."""
 def scan(self,hidden,conv,state):
  from causal_conv1d import causal_conv1d_fn
  from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
  z,raw,dt=self._project(hidden);history=torch.cat((conv,raw.transpose(1,2)),dim=-1).contiguous();values=causal_conv1d_fn(history,self.conv_weight,self.conv_bias,activation=self.activation)[...,self.d_conv:].transpose(1,2);conv.copy_(history[...,-self.d_conv:]);x,b,c=self._split_conv(values);n=self.d_state
  y,end=mamba_chunk_scan_combined(x.contiguous(),dt.contiguous(),self.A,F.pad(b,(0,128-n)).contiguous(),F.pad(c,(0,128-n)).contiguous(),chunk_size=256,D=self.D,dt_bias=self.dt_bias,dt_softplus=True,initial_states=F.pad(state,(0,128-n)).contiguous(),return_final_states=True);state.copy_(end[...,:n]);return self._readout(y.flatten(-2),z)

def compact_build(master,name):
 model,padded,description=build(master,name)
 if padded is None:return model,None,None,description
 ranks=description['effective_ranks'];compact=[t.share_q(t.q[:,:r].contiguous()) for t,r in zip(padded,ranks)]
 if len(set(ranks))>1:
  for t in compact:t.__class__=CompactScanWorkspace
 description={**description,'physical_ranks':ranks,'scan_workspace_rank':128 if len(set(ranks))>1 else ranks[0],'persistent_state_compact':True,'scope':'Original fixed G bases and ranks; genuinely compact per-layer state; Full Conv/projections retained, Q padding removed.'};return model,compact,padded,description

def check_pairs(a,b,project=None):
 checks=[]
 for i,pair in a.cache.items():
  checks.append(compare(pair[0],b.cache[i][0],TOL));expected=b.cache[i][1]
  if project is not None:
   tier=project[i]
   if tier.nheads!=tier.original_nheads:expected=expected[:,tier.head_ids]
   if tier.q is not None:expected=expected@tier.q
  checks.append(compare(pair[1],expected,TOL))
 return checks
