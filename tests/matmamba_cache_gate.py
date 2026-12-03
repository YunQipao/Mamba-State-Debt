"""Official fixed-tier native CUDA final-cache audit on validation-only input."""
import argparse,copy,importlib,sys,types,time,traceback
from pathlib import Path
import torch
from transformers import AutoTokenizer
from mamba_ssm.utils.generation import InferenceParams
from benchmark import load_rows
from runtime import ROOT,write_json,provenance,assert_close
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);torch.set_grad_enabled(False);torch.manual_seed(19);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
package=types.ModuleType('official_matmamba');package.__path__=[str(ROOT/'third_party/MatMamba/matmamba')];sys.modules['official_matmamba']=package
Mat=importlib.import_module('official_matmamba.mixer_seq_simple').MatMambaLMHeadModel
neox=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);gpt2=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt2',local_files_only=True);row=load_rows('validation')[0];tokens=gpt2.encode(neox.decode(row['tokens']),add_special_tokens=False);write_json(out/'provenance.json',provenance(vars(a)));rows=[];start=time.perf_counter();tol={'atol':.002,'rtol':.0002,'relative_l2':.00002}
for name in ['MatMamba-LM-130M-FineWeb','MatMamba-LM-370M-FineWeb']:
 m=Mat.from_pretrained(str(ROOT/'assets/models'/name),device='cuda',dtype=torch.float32).eval()
 for tier in [1,2,4,8]:
  for layer in m.backbone.layers:layer.mixer.chunk_size=256;layer.mixer.mixnmatch=True;layer.mixer.mixnmatch_dims=layer.mixer.d_model//tier
  for prefix in [1,128]:
   r={'model':name,'tier':tier,'prefix':prefix,'validation_sample_id':row['id']}
   try:
    ids=torch.tensor(tokens[:prefix+8],device='cuda')[None];whole=InferenceParams(max_seqlen=ids.shape[1],max_batch_size=1);expected=m(ids,inference_params=whole).logits
    par=InferenceParams(max_seqlen=ids.shape[1],max_batch_size=1);ys=[m(ids[:,:prefix],inference_params=par).logits];par.seqlen_offset=prefix
    for t in range(prefix,ids.shape[1]):ys.append(m(ids[:,t:t+1],inference_params=par).logits);par.seqlen_offset+=1
    r['logits_error']=assert_close(torch.cat(ys,1),expected,tol);r['states']={str(i):{kind:assert_close(x,y,tol) for kind,x,y in zip(['conv','ssm'],par.key_value_memory_dict[i],whole.key_value_memory_dict[i])} for i in whole.key_value_memory_dict}
    cloned=copy.deepcopy(par);first=next(iter(par.key_value_memory_dict));original=par.key_value_memory_dict[first][1].clone();cloned.key_value_memory_dict[first][1].zero_();assert torch.equal(par.key_value_memory_dict[first][1],original);r['clone_isolation']='pass';r['status']='pass'
   except Exception as e:r.update(status='fail',error=str(e),traceback=traceback.format_exc())
   rows.append(r);print(name,tier,prefix,r['status'],r.get('error',''),flush=True)
  del par,whole,ys,ids,expected
 del m
write_json(out/'cases.json',rows);summary={'status':'PASS' if all(r['status']=='pass' for r in rows) else 'FAIL','cases':len(rows),'passed':sum(r['status']=='pass' for r in rows),'wall_seconds':time.perf_counter()-start,'scope':'official fixed tiers, FP32 batch1, validation input, final full Conv/SSM cache and clone isolation; no dynamic width switches'};write_json(out/'summary.json',summary);print(summary);raise SystemExit(0 if summary['status']=='PASS' else 1)
