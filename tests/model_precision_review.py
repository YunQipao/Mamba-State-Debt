"""Actual learned models, long fixed-width caches and measured precision-patch cost."""
import argparse,copy,json,time,traceback
from pathlib import Path
import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
import mamba_ssm.ops.triton.ssd_combined as combined
import mamba_ssm.ops.triton.ssd_chunk_state as chunkstate
import mamba_ssm.ops.triton.ssd_chunk_scan as chunkscan
from recall_review import candidate,exclusivity
from review_provenance import ROOT,capture,write,seal
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/model-review.json');p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
if out.exists():raise RuntimeError('Fresh output required')
out.mkdir(parents=True);torch.set_grad_enabled(False);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
modules=[(combined,n) for n in ['_chunk_cumsum_fwd','_chunk_state_fwd','_chunk_scan_fwd']]+[(chunkstate,n) for n in ['_chunk_cumsum_fwd','_chunk_state_fwd']]+[(chunkscan,'_chunk_scan_fwd')];original={(m.__name__,n):getattr(m,n) for m,n in modules}
from scan_precision import enable
enable();write(out/'provenance.json',capture({**cfg,**vars(a)},files=[a.config,'assets/data/validation.jsonl'],models=cfg['models']))
source=json.loads((ROOT/'assets/data/validation.jsonl').read_text().splitlines()[0])['tokens'];source=(source*8)[:max(600,len(source))];tol=cfg['tolerance'];rows=[];timings=[];begin=time.perf_counter()
def compare(x,y):
 d=x.float()-y.float();relative=float(d.norm()/y.float().norm().clamp_min(1e-12));error={'relative_l2':relative,'max_abs':float(d.abs().max())};assert torch.allclose(x.float(),y.float(),atol=tol['atol'],rtol=tol['rtol']) and relative<=tol['relative_l2'],error;return error

def run(m,ids,prefix):
 trace={};hooks=[]
 for i,layer in enumerate(m.backbone.layers):
  def hook(mod,inp,out,i=i):trace.setdefault(i,[]).append(out[0].detach().cpu())
  hooks.append(layer.register_forward_hook(hook))
 par=InferenceParams(max_seqlen=ids.shape[1],max_batch_size=1);ys=[m(ids[:,:prefix],inference_params=par).logits];par.seqlen_offset=prefix
 for t in range(prefix,ids.shape[1]):ys.append(m(ids[:,t:t+1],inference_params=par).logits);par.seqlen_offset+=1
 for h in hooks:h.remove()
 return torch.cat(ys,1),par,{i:torch.cat(v,1) for i,v in trace.items()}
for name in cfg['models']:
 base=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/name),device='cpu',dtype=torch.float32).eval()
 for layer in base.backbone.layers:layer.mixer.chunk_size=cfg['chunk_size']
 cal=json.loads((ROOT/cfg['calibration_orders'][name]).read_text())
 for strategy in cfg['strategies']:
  m=candidate(base,strategy,cfg,cal)
  for length,prefix in cfg['length_prefix_pairs']:
   row={'model':name,'strategy':strategy,'length':length,'prefix':prefix}
   try:
    exclusivity();ids=torch.tensor(source[:length],device='cuda')[None];expected,whole,full_trace=run(m,ids,length);actual,par,trace=run(m,ids,prefix);row['logits']=compare(actual,expected);row['layers']={str(i):compare(trace[i],full_trace[i]) for i in trace};row['states']={str(i):{kind:compare(x,y) for kind,x,y in zip(['conv','ssm'],par.key_value_memory_dict[i],whole.key_value_memory_dict[i])} for i in whole.key_value_memory_dict};row['status']='pass'
   except Exception as exc:row.update(status='fail',error=repr(exc),traceback=traceback.format_exc())
   rows.append(row);write(out/'cases.json',rows);print(name,strategy,length,row['status'],row.get('error',''),flush=True)
  if m is base:base.to('cpu')
  else:del m
  torch.cuda.empty_cache()
 # Full-only precision overhead and numerical impact on exactly the same validation tokens.
 m=base.to('cuda')
 for length in cfg['performance_lengths']:
  ids=torch.tensor(source[:length],device='cuda')[None];ys={}
  for profile in ['official','fp64_cumsum']:
   if profile=='official':
    for module,n in modules:setattr(module,n,original[module.__name__,n])
   else:enable()
   for _ in range(cfg['warmup']):m(ids,num_last_tokens=1)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();samples=[]
   for _ in range(cfg['repetitions']):
    exclusivity();start=time.perf_counter();y=m(ids,num_last_tokens=1).logits;torch.cuda.synchronize();samples.append(time.perf_counter()-start)
   ys[profile]=y.detach().cpu();timings.append({'model':name,'length':length,'profile':profile,'raw_wall_seconds':samples,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':'Full stateless prefill, same weights/inputs, no CUDA graphs, default production autotuning; compile only in excluded warmup, outer audit wall retains it'})
  delta=ys['fp64_cumsum'].float()-ys['official'].float();timings[-1]['logits_patch_vs_official']={'relative_l2':float(delta.norm()/ys['official'].norm()),'max_abs':float(delta.abs().max())}
 enable();del base,m
write(out/'timing.json',timings);summary={'status':'PASS' if all(r['status']=='pass' for r in rows) else 'FAIL','cases':len(rows),'passed':sum(r['status']=='pass' for r in rows),'wall_seconds':time.perf_counter()-begin,'scope':cfg['scope']};write(out/'summary.json',summary);seal(out);print(summary)
