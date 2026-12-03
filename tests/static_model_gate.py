"""Real checkpoint fixed-width decode parity, no width switching."""
import argparse,copy,json,time,traceback
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm.ops.triton.layernorm_gated import rms_norm_ref
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from benchmark import load_rows
from runtime import ROOT,write_json,provenance,assert_close
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);torch.set_grad_enabled(False);torch.manual_seed(11);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;write_json(out/'provenance.json',provenance(vars(a)));rows=[];begin=time.perf_counter();source=load_rows('validation')[0]['tokens'];tol={'atol':.002,'rtol':.0002,'relative_l2':.00002}
class SelectedNorm(nn.Module):
 def __init__(self,norm,feature,before):
  super().__init__();self.weight=nn.Parameter(norm.weight.detach().clone());self.register_buffer('feature',feature);self.eps=norm.eps;self.before=before
 def forward(self,y,z):
  return rms_norm_ref(y[...,self.feature],self.weight[self.feature],None,z=z[...,self.feature],eps=self.eps,group_size=self.feature.numel(),norm_before_gate=self.before,upcast=True)
class SelectedOut(nn.Module):
 def __init__(self,out,feature):
  super().__init__();self.weight=nn.Parameter(out.weight.detach()[:,feature].clone());self.bias=None if out.bias is None else nn.Parameter(out.bias.detach().clone())
 def forward(self,y):return F.linear(y,self.weight,self.bias)
for name in ['mamba2-130m' ,'mamba2-370m']:
 base=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/name),device='cuda',dtype=torch.float32).eval()
 for policy in ['prefix','noncontiguous','anchor','random0']:
  model=copy.deepcopy(base);n=len(model.backbone.layers);anchors={j for x in [0,1,5,15,20,21,22,23] for j in range(x*(n//24),(x+1)*(n//24))}
  for i,layer in enumerate(model.backbone.layers):
   old=layer.mixer;old.chunk_size=256;h=old.nheads
   heads=list(range(h-2)) if policy=='prefix' else [x for x in range(h) if x not in [0,h//2]]
   if policy=='random0':heads=sorted(torch.randperm(h,generator=torch.Generator().manual_seed(i))[:h-2].tolist())
   if policy=='anchor':heads=list(range(h if i in anchors else h-3))
   layer.mixer=ElasticMamba2HeadBlock(old).eval();layer.mixer.set_active_head_indices(heads)
  del old
  shadow=None
  if policy=='random0':
   shadow=copy.deepcopy(base)
   for layer,physical in zip(shadow.backbone.layers,model.backbone.layers):
    mix=layer.mixer;mix.chunk_size=256;mix.use_mem_eff_path=False;heads=physical.mixer.default_active_head_indices;feature=(heads[:,None]*mix.headdim+torch.arange(mix.headdim,device='cuda')[None]).reshape(-1);mix.norm=SelectedNorm(mix.norm,feature,mix.norm_before_gate);mix.out_proj=SelectedOut(mix.out_proj,feature)
   del mix
  for prefix in [1,128]:
   row={'model':name,'policy':policy,'prefix':prefix,'sample_id':load_rows('validation')[0]['id']}
   try:
    ids=torch.tensor(source[:prefix+8],device='cuda')[None];expected=model(ids).logits
    if shadow is not None:
     independent=shadow(ids).logits;row['dense_shadow_reference_error']=assert_close(expected,independent,tol);row['active_head_ids']=[l.mixer.default_active_head_indices.tolist() for l in model.backbone.layers]
    par=InferenceParams(max_seqlen=ids.shape[1],max_batch_size=1);ys=[model(ids[:,:prefix],inference_params=par).logits];par.seqlen_offset=prefix
    for t in range(prefix,ids.shape[1]):ys.append(model(ids[:,t:t+1],inference_params=par).logits);par.seqlen_offset+=1
    row['logits_error']=assert_close(torch.cat(ys,1),expected,tol);whole=InferenceParams(max_seqlen=ids.shape[1],max_batch_size=1);model(ids,inference_params=whole);row['states']={str(i):{kind:assert_close(x,y,tol) for kind,x,y in zip(['conv','ssm'],par.key_value_memory_dict[i],whole.key_value_memory_dict[i])} for i in par.key_value_memory_dict};row['status']='pass'
   except Exception as exc:row.update(status='fail',error=str(exc),traceback=traceback.format_exc())
   rows.append(row);print(name,policy,prefix,row['status'],row.get('error',''),flush=True)
  del model,shadow
 del base
write_json(out/'cases.json',rows);write_json(out/'summary.json',{'status':'PASS' if all(r['status']=='pass' for r in rows) else 'FAIL','cases':len(rows),'passed':sum(r['status']=='pass' for r in rows),'wall_seconds':time.perf_counter()-begin,'scope':'fixed widths only, independent validation input, no State Debt schedule'})
raise SystemExit(0 if all(r['status']=='pass' for r in rows) else 1)
