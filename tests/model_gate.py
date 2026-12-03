import argparse,copy,json,time,traceback
from pathlib import Path
import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from mamba2_permutation_utils import permute_mamba2_heads_,make_head_index
from runtime import ROOT,provenance,write_json,assert_close,errors
p=argparse.ArgumentParser(); p.add_argument('--model',default='mamba2-130m'); p.add_argument('--chunk-size',type=int,default=256); p.add_argument('--output',required=True); args=p.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
torch.set_grad_enabled(False); torch.manual_seed(1337); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
m=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/args.model),device='cuda',dtype=torch.float32).eval()
for layer in m.backbone.layers: layer.mixer.chunk_size=args.chunk_size
write_json(out/'provenance.json',provenance(vars(args))); rows=[]; begin=time.perf_counter()
tol={'atol':0.002,'rtol':0.0002,'relative_l2':0.00002}
def run(model,ids,prefix,layer_trace=False):
    trace={}; handles=[]
    if layer_trace:
        for i,l in enumerate(model.backbone.layers):
            def hook(mod,inp,out,i=i): trace.setdefault(i,[]).append(out[0].detach().float().cpu())
            handles.append(l.register_forward_hook(hook))
    par=InferenceParams(max_seqlen=ids.shape[1],max_batch_size=ids.shape[0]); ys=[model(ids[:,:prefix],inference_params=par).logits]; par.seqlen_offset=prefix
    for i in range(prefix,ids.shape[1]): ys.append(model(ids[:,i:i+1],inference_params=par).logits); par.seqlen_offset+=1
    for h in handles: h.remove()
    return torch.cat(ys,1),par,{i:torch.cat(xs,1) for i,xs in trace.items()}
for prefix in [1,3,16,128]:
    row={'model':args.model,'prefix':prefix}
    try:
        ids=torch.randint(0,50277,(2,prefix+8),device='cuda'); full=m(ids).logits; actual,par,trace=run(m,ids,prefix,True)
        row['native_logits']=assert_close(actual,full,tol)
        # Full adapter must match native model including final conv/SSM caches.
        elastic=copy.deepcopy(m)
        for l in elastic.backbone.layers: l.mixer=ElasticMamba2HeadBlock(l.mixer).eval()
        ey,ep,et=run(elastic,ids,prefix,True); row['elastic_logits']=assert_close(ey,actual,tol)
        row['layers']={str(i):assert_close(et[i],trace[i],tol) for i in trace}
        row['states']={str(i):{'conv':assert_close(ep.key_value_memory_dict[i][0],par.key_value_memory_dict[i][0],tol),'ssm':assert_close(ep.key_value_memory_dict[i][1],par.key_value_memory_dict[i][1],tol)} for i in par.key_value_memory_dict}
        row['top1']=float((ey.argmax(-1)==actual.argmax(-1)).float().mean())
        # Full recomputation and checkpoint+same-token replay interface check.
        torch.cuda.synchronize(); recompute_start=time.perf_counter()
        _,recomputed,_=run(m,ids,ids.shape[1]); torch.cuda.synchronize(); row['full_recompute_wall_ms']=(time.perf_counter()-recompute_start)*1000; row['token_history_bytes']=ids.numel()*ids.element_size(); row['recompute_states']={}
        for i in par.key_value_memory_dict:
            original=par.key_value_memory_dict[i][1]; rerun=recomputed.key_value_memory_dict[i][1]; e=errors(original,rerun)
            e['max_abs_over_reference_max']=e['max_abs']/max(float(rerun.abs().max()),1e-12)
            e['original_elementwise_allclose']=bool(torch.allclose(original,rerun,atol=tol['atol'],rtol=tol['rtol']))
            row['recompute_states'][str(i)]=e
        # Native-vs-native chunk partition changes floating operation order.
        # Keep the original normwise ceiling, plus an equally strict infinity
        # norm ceiling; elementwise near-zero failures stay in the record.
        # Adapter-vs-native output/layer/cache checks above stay unchanged.
        assert all(e['relative_l2']<=tol['relative_l2'] and e['max_abs_over_reference_max']<=tol['relative_l2'] and e['original_elementwise_allclose'] for e in row['recompute_states'].values()),row['recompute_states']
        _,canonical,_=run(m,ids,prefix)
        assert all(torch.equal(canonical.key_value_memory_dict[i][j],par.key_value_memory_dict[i][j]) for i in par.key_value_memory_dict for j in [0,1])
        row['canonical_recompute']='bitwise exact; same native prefill/decode partition'

        row['status']='pass'; del elastic
    except Exception as e: row.update(status='fail',error=str(e),traceback=traceback.format_exc())
    rows.append(row); print(row['prefix'],row['status'],row.get('error',''),flush=True)
# Weight and state must share the same coordinate transform (ngroups=1).
ids=torch.randint(0,50277,(1,20),device='cuda'); _,par,_=run(m,ids[:,:16],16); ref=copy.deepcopy(par); base=m(ids[:,16:17],inference_params=ref).logits
for mode in ['synchronized','wrong_weight_only','wrong_cache_index']:
    row={'permutation':mode}
    try:
        cand=copy.deepcopy(m); cp=copy.deepcopy(par)
        for i,l in enumerate(cand.backbone.layers):
            mix=l.mixer; assert mix.ngroups==1
            perm=torch.arange(mix.nheads-1,-1,-1,device='cuda'); f=make_head_index(perm,mix.headdim)
            permute_mamba2_heads_(mix,perm)
            if mode!='wrong_weight_only':
                c,s=cp.key_value_memory_dict[i]; c[:,:mix.d_ssm]=c[:,:mix.d_ssm].index_select(1,f); s.copy_(s.index_select(1,perm if mode=='synchronized' else perm.roll(1)))
        y=cand(ids[:,16:17],inference_params=cp).logits; row['logits']=errors(y,base)
        if mode=='synchronized': assert_close(y,base,tol)
        else: assert row['logits']['relative_l2']>0.001
        row['status']='pass'; del cand
    except Exception as e: row.update(status='fail',error=str(e),traceback=traceback.format_exc())
    rows.append(row); print(mode,row['status'],row.get('error',''),flush=True)
write_json(out/'cases.json',rows); summary={'status':'PASS' if all(r['status']=='pass' for r in rows) else 'FAIL','passed':sum(r['status']=='pass' for r in rows),'cases':len(rows),'wall_seconds':time.perf_counter()-begin,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}; write_json(out/'summary.json',summary); print(summary)
raise SystemExit(0 if summary['status']=='PASS' else 1)
