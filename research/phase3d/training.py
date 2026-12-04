"""Differentiable physical Mamba2 slices and mergeable linear LoRA baselines."""
import copy,json,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from phase3b0r_packed import PackedMixer
from phase3b0_run import CAL

class LoRALinear(nn.Module):
 def __init__(self,base,rank=8,alpha=16):
  super().__init__();self.base=base;self.rank=rank;self.scale=alpha/rank
  self.a=nn.Parameter(base.weight.new_empty(rank,base.in_features));nn.init.kaiming_uniform_(self.a,a=5**.5)
  self.b=nn.Parameter(base.weight.new_zeros(base.out_features,rank))
 @property
 def weight(self):return self.base.weight
 @property
 def bias(self):return self.base.bias
 def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.a),self.b)*self.scale
 def merge(self):
  with torch.no_grad():self.base.weight.add_(self.b@self.a,alpha=self.scale)
  return self.base

def enable_training_layout():
 import mamba_ssm.modules.mamba2 as native
 if hasattr(native,'_phase3d_original_conv'):return
 native._phase3d_original_conv=native.causal_conv1d_fn
 def aligned_conv(x,*args,**kwargs):
  if x.stride(1)==1 and (x.stride(0)%8 or x.stride(2)%8):x=x.contiguous()
  return native._phase3d_original_conv(x,*args,**kwargs)
 native.causal_conv1d_fn=aligned_conv

def load_model(name='mamba2-130m'):
 enable_training_layout()
 model=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/name),device='cuda',dtype=torch.float32).eval()
 for l in model.backbone.layers:l.mixer.chunk_size=256;l.mixer.use_mem_eff_path=False
 return model

def orders(name):return json.loads((ROOT/CAL[name]).read_text())['orders']

def physical(model,order,fraction):
 result=copy.deepcopy(model);selection={}
 with torch.no_grad():
  for i,(l,original) in enumerate(zip(result.backbone.layers,model.backbone.layers)):
   m=l.mixer;original=original.mixer;keep=round(original.nheads*fraction);heads=sorted(order[i][:keep]);selection[i]=heads
   tier=PackedMixer(original,heads,False);width=tier.width
   m.d_inner=width;m.d_ssm=width;m.nheads=keep;m.expand=width/m.d_model
   def linear(w,b):
    z=nn.Linear(w.shape[1],w.shape[0],bias=b is not None,device=w.device,dtype=w.dtype)
    z.weight.copy_(w)
    if b is not None:z.bias.copy_(b)
    return z
   m.in_proj=linear(tier.in_weight,tier.in_bias);m.out_proj=linear(tier.out_weight,tier.out_bias)
   channels=tier.conv_weight.shape[0]
   m.conv1d=nn.Conv1d(channels,channels,m.d_conv,groups=channels,padding=m.d_conv-1,bias=tier.conv_bias is not None,device=tier.in_weight.device,dtype=tier.in_weight.dtype)
   m.conv1d.weight.copy_(tier.conv_weight[:,None]);m.conv1d.bias.copy_(tier.conv_bias)
   m.A_log=nn.Parameter(original.A_log[heads].clone());m.D=nn.Parameter(tier.D.clone());m.dt_bias=nn.Parameter(tier.dt_bias.clone())
   if m.rmsnorm:m.norm.weight=nn.Parameter(tier.norm_weight.clone());m.norm.group_size=width//m.ngroups
   m.use_mem_eff_path=False;m.chunk_size=256
 result.eval();return result,selection

def add_adapters(model,rank,alpha,ssm=False):
 for p in model.parameters():p.requires_grad_(False)
 for l in model.backbone.layers:
  m=l.mixer;m.in_proj=LoRALinear(m.in_proj,rank,alpha);m.out_proj=LoRALinear(m.out_proj,rank,alpha)
  if ssm:
   # Parameter-family mechanism baseline, not the original SDT dimension-selection algorithm.
   for p in (m.A_log,m.dt_bias,m.D,m.conv1d.weight,m.conv1d.bias):p.requires_grad_(True)
 return model

def merge(model):
 for l in model.backbone.layers:
  for name in ('in_proj','out_proj'):
   v=getattr(l.mixer,name)
   if isinstance(v,LoRALinear):setattr(l.mixer,name,v.merge())
 return model

def trainable_state(model):return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
def restore_trainable(model,state):
 with torch.no_grad():
  params=dict(model.named_parameters())
  for n,t in state.items():params[n].copy_(t)

def token_scores(model,ids,teacher=None):
 logits=model(ids).logits[:,:-1]
 ce=F.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten(),reduction='none').reshape(ids.shape[0],-1)
 if teacher is None:return logits,ce,None
 with torch.no_grad():t=teacher(ids).logits[:,:-1].float();prob=t.softmax(-1);logt=t.log_softmax(-1)
 kl=(prob*(logt-logits.float().log_softmax(-1))).sum(-1)
 return logits,ce,kl

def evaluate(model,rows,length=512,teacher=None):
 result=[]
 with torch.no_grad():
  for r in rows:
   ids=torch.tensor(r['tokens'][:length+1],device='cuda')[None]
   _,ce,kl=token_scores(model,ids,teacher)
   result.append({'id':r['id'],'input_sha256':r['input_sha256'],'tokens':ce.numel(),'nll':float(ce.mean()),
                  'nll_sum':float(ce.double().sum()),'kl':float(kl.mean()) if kl is not None else None})
 return result
