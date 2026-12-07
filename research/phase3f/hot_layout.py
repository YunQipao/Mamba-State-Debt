"""One hot width packs only disjoint input/Conv rows; output and norm remain views.

Explicit resident tradeoff. No custom kernel, no full-model speed asymmetry.
"""
from common import *
from shared_layout import SharedMixer,reorder,bind,storage_report
from phase3b0r_packed import PackedMixer
class HotMixer(SharedMixer):
 def __init__(self,m,k):
  super().__init__(m,k)
  if self.is_full:return
  w=self.width;f=self.full_width;b=self.bc;idx=torch.cat((torch.arange(w,device='cuda'),torch.arange(f,f+w,device='cuda'),torch.arange(2*f,2*f+2*b,device='cuda'),torch.arange(2*f+2*b,2*f+2*b+k,device='cuda')))
  self.in_weight=m.in_proj.weight.detach().index_select(0,idx).contiguous();self.in_bias=None if m.in_proj.bias is None else m.in_proj.bias.detach().index_select(0,idx).contiguous();self.conv_weight=torch.cat((m.conv1d.weight[:w,0],m.conv1d.weight[f:,0]),0).contiguous();self.conv_bias=None if m.conv1d.bias is None else torch.cat((m.conv1d.bias[:w],m.conv1d.bias[f:]),0).contiguous()
 def _project(self,h):return PackedMixer._project(self,h)
 def prefill(self,h,conv,state):return PackedMixer.prefill(self,h,conv,state)
 def step(self,h,conv,state):return PackedMixer.step(self,h,conv,state)
def hot_bind(model,counts):
 for i,l in enumerate(model.backbone.layers):l.mixer.packed=HotMixer(l.mixer,counts[i])
