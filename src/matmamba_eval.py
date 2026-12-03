"""Pinned official MatMamba model evaluation, separate tokenizer/training track."""
import argparse,importlib,sys,types,json,time,traceback,math,os
import benchmark
from pathlib import Path
import torch
from transformers import AutoTokenizer
from mamba_ssm.utils.generation import InferenceParams
from runtime import ROOT,provenance,write_json,assert_close,digest,model_architecture
from benchmark import load_rows,wiki_metrics,timing,lambada,summary_ci
p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--output',required=True); p.add_argument('--config',default='configs/matmamba.json'); a=p.parse_args(); cfg=json.loads(Path(a.config).read_text()); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
if (out/'raw.jsonl').exists(): raise RuntimeError('Use a fresh output directory; existing results must be preserved')
if not cfg['device'].startswith('cuda'): raise ValueError('Native CUDA gate cannot be replaced by CPU')
if os.environ.get('STATE_DEBT_SCAN_PRECISION','official_fp32_cumsum')!=cfg['scan_precision_profile']: raise ValueError('Precision profile mismatch')
torch.cuda.set_device(torch.device(cfg['device']).index or 0)
benchmark.DATA_ROOT=ROOT/cfg['data_root']
benchmark.WIKI_MANIFEST_PATH=ROOT/cfg['data_manifest']
benchmark.LAMBADA_MANIFEST_PATH=ROOT/cfg['lambada_manifest']
for path,key in [(benchmark.WIKI_MANIFEST_PATH,'data_manifest_sha256'),(benchmark.LAMBADA_MANIFEST_PATH,'lambada_manifest_sha256')]:
    assert digest(path.read_bytes())==cfg[key], 'Frozen manifest mismatch'
package=types.ModuleType('official_matmamba'); package.__path__=[str(ROOT/'third_party/MatMamba/matmamba')]; sys.modules['official_matmamba']=package
Mat=importlib.import_module('official_matmamba.mixer_seq_simple').MatMambaLMHeadModel
torch.set_grad_enabled(False); torch.manual_seed(cfg['seed']); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
m=Mat.from_pretrained(str(ROOT/'assets/models'/a.model),device=cfg['device'],dtype=getattr(torch,cfg['dtype'])).eval()
for layer in m.backbone.layers: layer.mixer.chunk_size=cfg['chunk_size']
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt2',local_files_only=True); neox=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
write_json(out/'architecture.json',model_architecture(m))
write_json(out/'provenance.json',provenance({**cfg,**vars(a),'model':a.model,'official_commit':'3233d4c7e7652ec13f203eb7b03f339c181660f6','tokenizer':'GPT-2 per paper section4.2','track':'official weights and unmodified model modules; evaluate existing trained slices, no retraining'})); rows=[]; gates=[]; begin=time.perf_counter()
inputs=[(r['id'],tok.encode(neox.decode(r['tokens']),add_special_tokens=False)) for r in load_rows('test')]; task=[{'id':r['id'],'context':tok.encode(neox.decode(r['context']),add_special_tokens=False),'target':tok.encode(neox.decode(r['target']),add_special_tokens=False)} for r in load_rows('lambada')]
def set_tier(tier):
    for layer in m.backbone.layers: layer.mixer.mixnmatch=True; layer.mixer.mixnmatch_dims=layer.mixer.d_model//tier
timing_id,timing_tokens=next((sid,ids) for sid,ids in inputs if len(ids)>=160)
for tier in cfg['tiers']:
    if time.perf_counter()-begin>cfg['budget_gpu_hours']*3600: raise RuntimeError('Budget exhausted; partial results retained')
    set_tier(tier)
    gate={'tier':tier}
    try:
        ids=torch.tensor(inputs[0][1][:24],device='cuda')[None]; expected=m(ids).logits; par=InferenceParams(max_seqlen=24,max_batch_size=1); ys=[m(ids[:,:16],inference_params=par).logits]; par.seqlen_offset=16
        for t in range(16,24): ys.append(m(ids[:,t:t+1],inference_params=par).logits); par.seqlen_offset+=1
        gate['logits_error']=assert_close(torch.cat(ys,1),expected,{'atol':0.002,'rtol':0.0002,'relative_l2':0.00002}); gate['status']='pass'
    except Exception as e: gate.update(status='fail',error=str(e),traceback=traceback.format_exc())
    gates.append(gate); print(a.model,tier,gate['status'],flush=True)
    if gate['status']!='pass': continue
    del ids,expected,par,ys
    torch.cuda.empty_cache()
    nllsum=0; ntokens=0; correct=0
    for sid,token_ids in inputs:
        ids=torch.tensor(token_ids,device='cuda')[None]
        if tier!=1:
            set_tier(1); full=m(ids).logits; set_tier(tier)
        y=m(ids).logits
        if tier==1:full=y
        metrics=wiki_metrics(y,full,ids,cfg['continuation_window']); rows.append({'task':'wikitext','id':sid,'input_sha256':digest(json.dumps(token_ids,separators=(',',':')).encode()),'tier':tier,**metrics}); nllsum+=metrics['nll_sum']; ntokens+=metrics['tokens']; del ids,y,full
    for row in task: result=lambada(m,row); correct+=result['correct']; rows.append({'task':'lambada','id':row['id'],'tier':tier,**result})
    with (out/'raw.jsonl').open('a') as f:
        for r in rows:
            if r['tier']==tier: f.write(json.dumps(r)+'\n')
    write_json(out/f'tier-{tier}.json',{'nll':nllsum/ntokens,'ppl':math.exp(nllsum/ntokens),'tokens':ntokens,'lambada_accuracy':correct/len(task),'examples':len(task),'timing_sample_id':timing_id,'timing':timing(m,timing_tokens,cfg)})
converted=[{**r,'strategy':'full' if r['tier']==1 else 'tier-'+str(r['tier']),'mask_seed':None,'status':'ok'} for r in rows]
paired=summary_ci(converted,{**cfg,'seed':cfg['statistics_seed']}) if any(r['tier']==1 for r in rows) else {}
write_json(out/'summary.json',{'paired_statistics':paired,'gates':gates,'wall_seconds':time.perf_counter()-begin,'comparability':'GPT2 tokenizer, FineWeb trained nested checkpoints, different training tokens and checkpoints; raw PPL not compared directly with NeoX-tokenized Pile Mamba2; official pretraining results not reproduced'})
