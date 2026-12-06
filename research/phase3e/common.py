"""Phase3E-only adapters. No changes to accepted historical implementations."""
import copy,json,sys,time
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'research/phase3d')]
from training import load_model,orders
from phase3b0r_packed import PackedMixer
from phase3b0r_gate import setup
from phase3b0_run import CAL,TOL
from review_provenance import capture,write,seal,sha
from phase3a_run import Guard
from runtime import assert_close,errors

def rows(path):return [json.loads(s) for s in (ROOT/path).read_text().splitlines()]
def init(output,extra=(),cuda=True,spec=None):
 cfg=json.loads((ROOT/'research/phase3e/config.json').read_text())
 if cuda:
  assert cfg['model']=='mamba2-130m','Phase3E new execution is accepted only for130M;370M is a mapping recipe, not an accepted new experiment'
  setup(cfg,cfg['model'])
 out=ROOT/output;out.mkdir(parents=True,exist_ok=False)
 files=['research/phase3e/config.json','research/phase3e/PROTOCOL.md',CAL[cfg['model']]]
 files += [str(p.relative_to(ROOT)) for p in (ROOT/'research/phase3e').glob('*.py')]
 files += ['research/phase3d/training.py','research/phase3d/gate.py','research/phase3d/functional_schedule.py',*extra]
 write(out/'provenance.json',capture({**cfg,**(spec or {}),'command':sys.argv},files,models=[cfg['model']] if cuda else ['gpt-neox-20b'],cuda=cuda))
 return cfg,out

def physical_selection(model,selection):
 """Generalize accepted D1 physical extraction to unequal per-layer counts."""
 result=copy.deepcopy(model)
 with torch.no_grad():
  for i,(layer,original) in enumerate(zip(result.backbone.layers,model.backbone.layers)):
   m=layer.mixer;original=original.mixer;heads=selection[i];tier=PackedMixer(original,heads,False);width=tier.width
   m.d_inner=width;m.d_ssm=width;m.nheads=len(heads);m.expand=width/m.d_model
   def linear(w,b):
    z=nn.Linear(w.shape[1],w.shape[0],bias=b is not None,device=w.device,dtype=w.dtype);z.weight.copy_(w)
    if b is not None:z.bias.copy_(b)
    return z
   m.in_proj=linear(tier.in_weight,tier.in_bias);m.out_proj=linear(tier.out_weight,tier.out_bias)
   c=tier.conv_weight.shape[0];m.conv1d=nn.Conv1d(c,c,m.d_conv,groups=c,padding=m.d_conv-1,bias=tier.conv_bias is not None,device=tier.in_weight.device,dtype=tier.in_weight.dtype)
   m.conv1d.weight.copy_(tier.conv_weight[:,None])
   if tier.conv_bias is not None:m.conv1d.bias.copy_(tier.conv_bias)
   m.A_log=nn.Parameter(original.A_log[heads].clone());m.D=nn.Parameter(tier.D.clone());m.dt_bias=nn.Parameter(tier.dt_bias.clone())
   if m.rmsnorm:m.norm.weight=nn.Parameter(tier.norm_weight.clone());m.norm.group_size=width//m.ngroups
   m.use_mem_eff_path=False;m.chunk_size=256
 return result.eval().requires_grad_(False)

def stats(logits,row):
 if row['task']=='wiki':
  ce=nn.functional.cross_entropy(logits[0,:-1].float(),torch.tensor(row['tokens'][1:],device=logits.device),reduction='none')
  return {'nll':float(ce.double().mean()),'nll_sum':float(ce.double().sum()),'predicted_tokens':len(ce)}
 y=logits[0,-1].float();p=y.log_softmax(-1);target=row['target_token'];labels=row['label_ids']
 return {'answer_nll':float(-p[target]),'answer_probability':float(p[target].exp()),'correct':int(int(y.argmax())==target),'correct_four':int(labels[int(y[labels].argmax())]==target),'prediction':int(y.argmax())}

def unique_bytes(tensors):
 storages={}
 for t in tensors:
  s=t.untyped_storage();storages[(s.data_ptr(),s.nbytes())]=s.nbytes()
 return sum(storages.values())
