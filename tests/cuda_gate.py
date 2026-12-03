"""Native CUDA acceptance, standalone JSONL retains every failure."""
import argparse,copy,itertools,json,time,traceback,os
from pathlib import Path
import torch
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.utils.generation import InferenceParams
from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from runtime import ROOT,provenance,write_json,errors,assert_close
p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/gate.json'); p.add_argument('--output',required=True); a=p.parse_args()
cfg=json.loads(Path(a.config).read_text()); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available(),'Native CUDA is mandatory'
assert cfg.get('scan_precision_profile','official_fp32_cumsum')==os.environ.get('STATE_DEBT_SCAN_PRECISION','official_fp32_cumsum'),'precision profile/config mismatch'
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
torch.manual_seed(cfg['seed']); torch.set_grad_enabled(False)
write_json(out/'provenance.json',provenance(cfg)); started=time.perf_counter(); rows=[]
if (out/'cases.jsonl').exists(): rows=[json.loads(x) for x in (out/'cases.jsonl').read_text().splitlines()]
keys=('dtype','groups','rmsnorm','batch','prefix','heads')
completed={tuple(r.get(k) for k in keys) for r in rows if 'negative' not in r}
def record(row):
    rows.append(row)
    with (out/'cases.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
def params(n,b): return InferenceParams(max_seqlen=n,max_batch_size=b)
def run(m,x,prefix):
    par=params(x.shape[1],x.shape[0]); ys=[m(x[:,:prefix],inference_params=par)]
    par.seqlen_offset=prefix
    for t in range(prefix,x.shape[1]):
        ys.append(m(x[:,t:t+1],inference_params=par)); par.seqlen_offset+=1
    return torch.cat(ys,1),par
for dtype_name,g,norm,b,prefix,headset in itertools.product(cfg['dtypes'],cfg['groups'],cfg['rmsnorm'],cfg['batch_sizes'],cfg['prefix_lengths'],cfg['head_sets']):
    row=dict(dtype=dtype_name,groups=g,rmsnorm=norm,batch=b,prefix=prefix,heads=headset)
    if tuple(row.get(k) for k in keys) in completed: continue
    try:
        dtype=getattr(torch,dtype_name); tol=cfg['fp32' if dtype==torch.float32 else 'bf16']
        native=Mamba2(d_model=cfg['d_model'],d_state=cfg['d_state'],headdim=cfg['headdim'],ngroups=g,rmsnorm=norm,layer_idx=0,chunk_size=cfg.get('chunk_size',256),device='cuda',dtype=dtype).eval()
        block=ElasticMamba2HeadBlock(native).eval()
        hs=None if headset=='full' else (list(range(8)) if headset=='contiguous' else [0,2,5,7,8,10,13,15])
        block.set_active_head_indices(hs)
        x=torch.randn(b,prefix+cfg['decode_length'],cfg['d_model'],device='cuda',dtype=dtype)
        expected=block(x); actual,par=run(block,x,prefix)
        row['elastic_forward_vs_step']=assert_close(actual,expected,tol)
        # All-token CUDA stepping is an independent cache update ordering.
        cy,sy=block.allocate_inference_cache(b,x.shape[1]); step_y=[]
        for token in x.split(1,1): step_y.append(block.step(token,cy,sy,hs))
        row['elastic_step_vs_prefill']=assert_close(torch.cat(step_y,1),actual,tol)
        row['conv']=assert_close(par.key_value_memory_dict[0][0],cy,tol)
        row['ssm']=assert_close(par.key_value_memory_dict[0][1],sy,tol)
        # Clone, replay, reset, and batch separation use real states and kernels.
        cloned=copy.deepcopy(par); original=[s.clone() for s in par.key_value_memory_dict[0]]
        token=torch.randn(b,1,cfg['d_model'],device='cuda',dtype=dtype)
        y1=block(token,inference_params=cloned); clone2=copy.deepcopy(par)
        y2=block(token,inference_params=clone2); assert torch.equal(y1,y2)
        assert all(torch.equal(s,o) for s,o in zip(par.key_value_memory_dict[0],original))
        par.seqlen_offset=0; reset=block(x[:,:prefix],inference_params=par)
        fresh=params(x.shape[1],b); assert torch.equal(reset,block(x[:,:prefix],inference_params=fresh))
        if b==2:
            independent,_=run(block,x[:1],prefix)
            row['batch_isolation']=assert_close(independent,actual[:1],tol)
        if hs is None:
            native_full=native(x); native_y,np=run(native,x,prefix)
            row['native_forward_vs_step']=assert_close(native_y,native_full,tol)
            row['native_vs_elastic']=assert_close(actual,native_y,tol)
            for name,s1,s2 in zip(['native_conv','native_ssm'],par.key_value_memory_dict[0],np.key_value_memory_dict[0]):
                # par was reset above; compare independent all-step final cache instead.
                row[name]=assert_close(cy if name=='native_conv' else sy,s2,tol)
        row['status']='pass'
    except Exception as exc:
        row.update(status='fail',error=str(exc),traceback=traceback.format_exc())
    record(row)
    if len(rows)%24==0: print(len(rows),'cases',sum(r['status']=='fail' for r in rows),'fail',flush=True)
# Deliberately broken cache indices and contamination must be detected.
for mode in ['wrong_head_cache','contamination','wrong_offset','width_change','batch_mismatch']:
    row={'negative':mode}
    if any(r.get('negative')==mode for r in rows): continue
    try:
        m=Mamba2(d_model=256,d_state=64,headdim=32,ngroups=1,layer_idx=0,device='cuda',dtype=torch.float32).eval(); block=ElasticMamba2HeadBlock(m).eval()
        x=torch.randn(2,17,256,device='cuda'); _,par=run(block,x[:,:16],8); good=copy.deepcopy(par); bad=copy.deepcopy(par)
        if mode=='wrong_head_cache': bad.key_value_memory_dict[0][1].copy_(bad.key_value_memory_dict[0][1].flip(1))
        elif mode=='contamination': bad.key_value_memory_dict[0][0].add_(10); bad.key_value_memory_dict[0][1].add_(10)
        elif mode=='wrong_offset': bad.key_value_memory_dict.clear()
        elif mode=='width_change': block.set_active_head_indices([0,1,2,3])
        if mode in ['wrong_offset','width_change','batch_mismatch']:
            try: block(x[:1,-1:] if mode=='batch_mismatch' else x[:,-1:],inference_params=bad)
            except (ValueError,NotImplementedError): row['status']='pass'
            else: raise AssertionError('invalid cache accepted')
        else:
            ref=block(x[:,-1:],inference_params=good); wrong=block(x[:,-1:],inference_params=bad)
            row['error_detected']=errors(wrong,ref); assert row['error_detected']['relative_l2']>0.01; row['status']='pass'
    except Exception as exc: row.update(status='fail',error=str(exc),traceback=traceback.format_exc())
    record(row)
torch.cuda.synchronize(); summary={'status':'PASS' if all(r['status']=='pass' for r in rows) else 'FAIL','cases':len(rows),'passed':sum(r['status']=='pass' for r in rows),'failed':sum(r['status']=='fail' for r in rows),'wall_seconds':time.perf_counter()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'stage':'2A block gate; model-level gate separately required'}
write_json(out/'summary.json',summary); print(json.dumps(summary),flush=True)
raise SystemExit(0 if summary['status']=='PASS' else 1)
