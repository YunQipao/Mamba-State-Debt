"""Pinned official MatMamba model evaluation, separate tokenizer/training track."""
import argparse,importlib,sys,types,json,time,traceback,math
from pathlib import Path
import torch
from transformers import AutoTokenizer
from mamba_ssm.utils.generation import InferenceParams
from runtime import ROOT,provenance,write_json,assert_close
from benchmark import load_rows,wiki_metrics,timing,lambada
p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
package=types.ModuleType('official_matmamba'); package.__path__=[str(ROOT/'third_party/MatMamba/matmamba')]; sys.modules['official_matmamba']=package
Mat=importlib.import_module('official_matmamba.mixer_seq_simple').MatMambaLMHeadModel
torch.set_grad_enabled(False); torch.manual_seed(9); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
m=Mat.from_pretrained(str(ROOT/'assets/models'/a.model),device='cuda',dtype=torch.float32).eval()
for layer in m.backbone.layers: layer.mixer.chunk_size=16
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt2',local_files_only=True); neox=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
write_json(out/'provenance.json',provenance({'model':a.model,'official_commit':'3233d4c7e7652ec13f203eb7b03f339c181660f6','tokenizer':'GPT-2 per paper section4.2','track':'official weights and unmodified model modules; evaluate existing trained slices, no retraining'})); rows=[]; gates=[]; begin=time.perf_counter()
inputs=[(r['id'],tok.encode(neox.decode(r['tokens']),add_special_tokens=False)) for r in load_rows('test')]; task=[{'id':r['id'],'context':tok.encode(neox.decode(r['context']),add_special_tokens=False),'target':tok.encode(neox.decode(r['target']),add_special_tokens=False)} for r in load_rows('lambada')]
for tier in [1,2,4,8]:
    for layer in m.backbone.layers: layer.mixer.mixnmatch=True; layer.mixer.mixnmatch_dims=layer.mixer.d_model//tier
    gate={'tier':tier}
    try:
        ids=torch.tensor(inputs[0][1][:24],device='cuda')[None]; expected=m(ids).logits; par=InferenceParams(max_seqlen=24,max_batch_size=1); ys=[m(ids[:,:16],inference_params=par).logits]; par.seqlen_offset=16
        for t in range(16,24): ys.append(m(ids[:,t:t+1],inference_params=par).logits); par.seqlen_offset+=1
        gate['logits_error']=assert_close(torch.cat(ys,1),expected,{'atol':0.002,'rtol':0.0002,'relative_l2':0.00002}); gate['status']='pass'
    except Exception as e: gate.update(status='fail',error=str(e),traceback=traceback.format_exc())
    gates.append(gate); print(a.model,tier,gate['status'],flush=True)
    if gate['status']!='pass': continue
    nllsum=0; ntokens=0; correct=0
    for sid,token_ids in inputs:
        ids=torch.tensor(token_ids,device='cuda')[None]; y=m(ids).logits; metrics=wiki_metrics(y,y,ids,32); rows.append({'task':'wikitext','id':sid,'tier':tier,**metrics}); nllsum+=metrics['nll_sum']; ntokens+=metrics['tokens']; del ids,y
    for row in task: result=lambada(m,row); correct+=result['correct']; rows.append({'task':'lambada','id':row['id'],'tier':tier,**result})
    with (out/'raw.jsonl').open('a') as f:
        for r in rows:
            if r['tier']==tier: f.write(json.dumps(r)+'\n')
    write_json(out/f'tier-{tier}.json',{'nll':nllsum/ntokens,'ppl':math.exp(nllsum/ntokens),'tokens':ntokens,'lambada_accuracy':correct/len(task),'examples':len(task),'timing':timing(m,inputs[0][1],{'decode_tokens':32,'timing_warmup':5,'timing_repeats':30})})
write_json(out/'summary.json',{'gates':gates,'wall_seconds':time.perf_counter()-begin,'comparability':'GPT2 tokenizer, FineWeb trained nested checkpoints, different training tokens and checkpoints; raw PPL not compared directly with NeoX-tokenized Pile Mamba2; official pretraining results not reproduced'})
