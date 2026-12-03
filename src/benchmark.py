"""Static pretrained baselines, paired teacher forcing and real GPU timing."""
import argparse,copy,json,math,time,traceback,os,subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from allocation import compute_grad_weight_head_orders
from runtime import ROOT,provenance,write_json,digest,model_architecture

DATA_ROOT=ROOT/'assets/data'
WIKI_MANIFEST_PATH=ROOT/'results/public/data_manifest.json'
LAMBADA_MANIFEST_PATH=ROOT/'results/public/lambada_manifest.json'
def load_rows(name):
    rows=[json.loads(x) for x in (DATA_ROOT/f'{name}.jsonl').read_text().splitlines()]
    if name in ['calibration','validation','test','smoke_wikitext']:
        meta=json.loads(WIKI_MANIFEST_PATH.read_text()); role='capability_smoke' if name=='smoke_wikitext' else name; expected={r['id']:r['token_sha256'] for r in meta['splits'][role]}
    else:
        meta=json.loads(LAMBADA_MANIFEST_PATH.read_text()); expected={r['id']:r['token_sha256'] for r in meta['capability_samples' if name=='smoke_lambada' else 'samples']}
    assert {r['id'] for r in rows}==set(expected),'Sample cohort/manifest mismatch'
    for row in rows:
        assert row['token_sha256']==expected[row['id']],'Manifest input fingerprint mismatch'
        payload=row['tokens'] if 'tokens' in row else [row['context'],row['target']]
        assert digest(json.dumps(payload,separators=(',',':')).encode())==row['token_sha256'],'Token payload fingerprint mismatch'
    return rows
def cache_bytes(p): return sum(x.numel()*x.element_size() for pair in p.key_value_memory_dict.values() for x in pair)
def timing(model,tokens,cfg):
    layout={}
    prefix=cfg.get('prefill_tokens',128)
    if len(tokens)<prefix+cfg['decode_tokens']: raise ValueError('Timing input shorter than configured prefill+decode')
    ids=torch.tensor(tokens[:prefix],device='cuda')[None]; decode=torch.tensor(tokens[prefix:prefix+cfg['decode_tokens']],device='cuda')
    def run():
        free,total=torch.cuda.mem_get_info()
        external_bytes=total-free-torch.cuda.memory_reserved()
        gpu_query=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
        process_count=sum(line.strip().isdigit() for line in gpu_query.stdout.splitlines())
        if gpu_query.returncode!=0 or process_count==0: raise RuntimeError('Cannot establish GPU exclusivity; timing aborted')
        if process_count>1: raise RuntimeError('GPU contention: multiple GPU processes; timing aborted, quality rows retained')
        if process_count==0 and external_bytes>cfg.get('external_memory_limit_bytes',8*1024**3): raise RuntimeError('GPU contention or unaccounted memory; timing aborted')
        p=InferenceParams(max_seqlen=ids.shape[1]+len(decode),max_batch_size=1)
        t=time.perf_counter(); model(ids,inference_params=p,num_last_tokens=1); torch.cuda.synchronize(); pre=time.perf_counter()-t; p.seqlen_offset=ids.shape[1]
        t=time.perf_counter()
        for token in decode:
            model(token.reshape(1,1),inference_params=p,num_last_tokens=1); p.seqlen_offset+=1
        torch.cuda.synchronize(); dec=time.perf_counter()-t
        if not layout:
            layout.update({str(i):[{'shape':list(t.shape),'stride':list(t.stride()),'dtype':str(t.dtype)} for t in pair] for i,pair in p.key_value_memory_dict.items()})
        return pre,dec,cache_bytes(p)
    with torch.no_grad():
        for _ in range(cfg['timing_warmup']): run()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); samples=[run() for _ in range(cfg['timing_repeats'])]
    pre=np.array([x[0] for x in samples]); dec=np.array([x[1] for x in samples]); return {'prefill_tokens':prefix,'decode_tokens':len(decode),'input_sha256':digest(json.dumps(tokens[:prefix+len(decode)],separators=(',',':')).encode()),'raw_seconds':samples,'prefill_mean_ms':float(pre.mean()*1000),'prefill_std_ms':float(pre.std(ddof=1)*1000),'decode_mean_ms_per_token':float(dec.mean()*1000/len(decode)),'decode_std_ms_per_token':float(dec.std(ddof=1)*1000/len(decode)),'prefill_p50_ms':float(np.median(pre)*1000),'prefill_p95_ms':float(np.quantile(pre,.95)*1000),'decode_ms_per_token':float(np.median(dec)*1000/len(decode)),'decode_tokens_per_second':float(len(decode)/np.median(dec)),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'cache_layout':layout,'cache_bytes':samples[0][2],'replay_buffer_bytes':0,'includes':'synchronized end-to-end Python dispatch, full projections/conv, gather/scatter, kernels, cache writes; no CUDA graphs'}

def wiki_metrics(y,full,ids,window):
    lp=y[:,:-1].float().log_softmax(-1); q=full[:,:-1].float().log_softmax(-1); targets=ids[:,1:]
    nll=-lp.gather(-1,targets[...,None]).squeeze(-1); kl=(q.exp()*(q-lp)).sum(-1)
    return {'nll_sum':float(nll.sum()),'tokens':targets.numel(),'nll':float(nll.mean()),'ppl':math.exp(float(nll.mean())),'continuation_nll':float(nll[:,-window:].mean()),'kl_full_to_baseline':float(kl.mean()),'top1_agreement':float((lp.argmax(-1)==q.argmax(-1)).float().mean())}

def lambada(model,row):
    context=row['context']; target=row['target']; ids=torch.tensor(context+target,device='cuda')[None]
    y=model(ids).logits.float(); pos=len(context)-1; lp=y[:,pos:pos+len(target)].log_softmax(-1); t=torch.tensor(target,device='cuda')
    return {'correct':int(torch.equal(lp.argmax(-1)[0],t)),'nll_sum':float(-lp[0].gather(-1,t[:,None]).sum()),'tokens':len(target),'protocol':'last-word exact greedy under teacher-forced target prefix; multi-token agreement, official full-task scores not claimed'}

def summary_ci(rows,cfg):
    rng=np.random.default_rng(cfg['seed']); out={}
    for task in sorted({r['task'] for r in rows if r['status']=='ok'}):
        for key in sorted({(r['strategy'],r['mask_seed']) for r in rows if r.get('task')==task and r['status']=='ok'}):
            rs=[r for r in rows if r.get('task')==task and (r['strategy'],r['mask_seed'])==key and r['status']=='ok']; base={r['id']:r for r in rows if r.get('task')==task and r['strategy']=='full' and r['status']=='ok'}
            if rs and 'nll' in rs[0]:
                vals=np.array([r['nll'] for r in rs]); delta=np.array([r['nll']-base[r['id']]['nll'] for r in rs]); boots=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(cfg['bootstrap_resamples'])]); result={'documents':len(rs),'nll':sum(r['nll_sum'] for r in rs)/sum(r['tokens'] for r in rs),'delta_nll_mean':float(delta.mean()),'delta_nll_std':float(delta.std(ddof=1)),'paired_document_delta_nll_ci95':np.quantile(boots,[.025,.975]).tolist(),'kl':float(np.mean([r['kl_full_to_baseline'] for r in rs])),'top1':float(np.mean([r['top1_agreement'] for r in rs]))}; result['ppl']=math.exp(result['nll'])
            else:
                vals=np.array([r['correct'] for r in rs]); delta=vals-np.array([base[r['id']]['correct'] for r in rs]); boots=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(cfg['bootstrap_resamples'])]); result={'examples':len(rs),'accuracy':float(vals.mean()),'paired_delta_accuracy_ci95':np.quantile(boots,[.025,.975]).tolist()}
            out[f'{task}/{key[0]}/{key[1]}']=result
    return out

def main():
    global DATA_ROOT,WIKI_MANIFEST_PATH,LAMBADA_MANIFEST_PATH
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/benchmark.json'); p.add_argument('--model',required=True); p.add_argument('--output',required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args(); cfg=json.loads(Path(a.config).read_text()); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if cfg.get('scan_precision_profile','official_fp32_cumsum')!=os.environ.get('STATE_DEBT_SCAN_PRECISION','official_fp32_cumsum'): raise ValueError('Precision profile/config mismatch')
    DATA_ROOT=ROOT/cfg.get('data_root','assets/data')
    WIKI_MANIFEST_PATH=ROOT/cfg.get('data_manifest','results/public/data_manifest.json')
    LAMBADA_MANIFEST_PATH=ROOT/cfg.get('lambada_manifest','results/public/lambada_manifest.json')
    for path,key in [(WIKI_MANIFEST_PATH,'data_manifest_sha256'),(LAMBADA_MANIFEST_PATH,'lambada_manifest_sha256')]:
        if key in cfg: assert digest(path.read_bytes())==cfg[key],'Frozen data manifest hash mismatch'
    if not cfg['device'].startswith('cuda'): raise ValueError('Native Mamba2 benchmark requires CUDA; CPU cannot substitute')
    torch.cuda.set_device(torch.device(cfg['device']).index or 0)
    torch.manual_seed(cfg['seed']); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/a.model),device=cfg['device'],dtype=getattr(torch,cfg['dtype'])).eval()
    for layer in model.backbone.layers: layer.mixer.chunk_size=cfg.get('chunk_size',256)
    write_json(out/'architecture.json',model_architecture(model)); write_json(out/'provenance.json',provenance({**cfg,**vars(a)})); begin=time.perf_counter()
    task_names=cfg.get('tasks',['wikitext','lambada']); lm_names=[x for x in task_names if x!='lambada']
    if not task_names or len(lm_names)>1 or any(x not in ['wikitext','c4','fineweb','language_modeling','lambada'] for x in task_names): raise ValueError('Unsupported task protocol; one LM corpus plus optional LAMBADA per run')
    lm_label=lm_names[0] if lm_names else None
    test=(load_rows('smoke_wikitext') if a.smoke else load_rows('test')[:cfg['wikitext_test_documents']]) if lm_names else []
    task=(load_rows('smoke_lambada') if a.smoke else load_rows('lambada')[:cfg['lambada_test_examples']]) if 'lambada' in task_names else []
    timing_tokens=(test or load_rows('validation'))[0]['tokens']
    cal=load_rows('calibration')[:cfg['calibration_documents']]
    allhash=[{r['document_sha256'] for r in x} for x in [cal,load_rows('validation'),test]]; assert all(not(allhash[i]&allhash[j]) for i in range(3) for j in range(i))
    plans=[('full',None)] if a.smoke else [('full',None),('static_prefix',None)]+[('random',seed) for seed in cfg['mask_seeds']]+[('gradient',None),('anchor',None)]
    selected=set(cfg.get('strategies',['full','static_prefix','random','gradient','anchor']))
    if not selected<= {'full','static_prefix','random','gradient','anchor'} or 'full' not in selected: raise ValueError('Unknown strategy or missing Full pairing reference')
    plans=[plan for plan in plans if plan[0] in selected]
    rows=[]; orders=None; calibration_seconds=0; overall_peak=0
    if (out/'raw.jsonl').exists():
        if not a.resume: raise RuntimeError('Existing raw results: use a fresh directory or --resume')
        rows=[json.loads(s) for s in (out/'raw.jsonl').read_text().splitlines()]
    completed={(r['task'],r['id'],r['strategy'],r['mask_seed']) for r in rows if r['status']=='ok'}
    if a.resume and (out/'calibration.json').exists():
        saved=json.loads((out/'calibration.json').read_text()); orders=[torch.tensor(x,device='cuda') for x in saved['orders']]; calibration_seconds=saved['seconds']
    def emit(r):
        rows.append(r)
        with (out/'raw.jsonl').open('a') as f: f.write(json.dumps(r)+'\n')
    for strategy,seed in plans:
        if time.perf_counter()-begin>cfg['budget_gpu_hours']*3600: raise RuntimeError('GPU wall-time budget exhausted; partial rows retained')
        if strategy in ['gradient','anchor'] and orders is None:
            torch.cuda.reset_peak_memory_stats(); st=time.perf_counter(); samples=[torch.tensor(r['tokens']) for r in cal]
            orders=compute_grad_weight_head_orders(model,list(enumerate(l.mixer for l in model.backbone.layers)),samples,'cuda'); torch.cuda.synchronize(); calibration_seconds=time.perf_counter()-st
            write_json(out/'calibration.json',{'seconds':calibration_seconds,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'training_tokens':0,'gradient_calibration_tokens':sum(len(r['tokens'])-1 for r in cal),'document_ids':[r['id'] for r in cal],'orders':[x.tolist() for x in orders],'formula':'sum abs(weight * accumulated dNLL/dweight) per head on z/x/dt/conv/A/D/norm/out_proj; shared BC excluded; from legacy Phase13'})
        candidate=model
        counts=[]
        if strategy!='full':
            candidate=copy.deepcopy(model)
            for i,l in enumerate(candidate.backbone.layers):
                mix=l.mixer; h=mix.nheads; n=len(candidate.backbone.layers)
                if strategy=='anchor':
                    anchors={j for x in cfg['anchors_24'] for j in range(x*(n//24),(x+1)*(n//24))}; k=h if i in anchors else h-cfg['anchor_removed_nonanchor']
                else: k=h-cfg['uniform_removed_heads']
                order=orders[i] if strategy in ['gradient','anchor'] else (torch.randperm(h,generator=torch.Generator().manual_seed(seed*1000+i)) if strategy=='random' else torch.arange(h))
                active=sorted(order[:k].tolist()); counts.append(k); l.mixer=ElasticMamba2HeadBlock(mix).eval(); l.mixer.set_active_head_indices(active)
            expected=sum(l.mixer.nheads-cfg['uniform_removed_heads'] for l in model.backbone.layers); assert sum(counts)==expected
            del mix
        with torch.no_grad():
            for r in test:
                if (lm_label,r['id'],strategy,seed) in completed: continue
                if time.perf_counter()-begin>cfg['budget_gpu_hours']*3600: raise RuntimeError('GPU wall-time budget exhausted')
                meta={'task':lm_label,'id':r['id'],'input_sha256':r['token_sha256'],'strategy':strategy,'mask_seed':seed,'head_budget':sum(counts) if counts else sum(l.mixer.nheads for l in model.backbone.layers),'status':'ok'}
                try:
                    ids=torch.tensor(r['tokens'],device='cuda')[None]; full=model(ids).logits; y=full if strategy=='full' else candidate(ids).logits
                    emit({**meta,**wiki_metrics(y,full,ids,cfg['continuation_window'])}); del y,full,ids
                except Exception as e: emit({**meta,'status':'error','error':str(e),'traceback':traceback.format_exc()})
            for r in task:
                if ('lambada',r['id'],strategy,seed) in completed: continue
                if time.perf_counter()-begin>cfg['budget_gpu_hours']*3600: raise RuntimeError('GPU wall-time budget exhausted')
                meta={'task':'lambada','id':r['id'],'input_sha256':r['token_sha256'],'strategy':strategy,'mask_seed':seed,'status':'ok'}
                try: emit({**meta,**lambada(candidate,r)})
                except Exception as e: emit({**meta,'status':'error','error':str(e),'traceback':traceback.format_exc()})
            overall_peak=max(overall_peak,torch.cuda.max_memory_allocated())
            if not a.smoke and not (out/f'timing-{strategy}-{seed}.json').exists():
                if candidate is not model: model.to('cpu')
                torch.cuda.empty_cache()
                timed=timing(candidate,timing_tokens,cfg)
                overall_peak=max(overall_peak,timed['peak_allocated_bytes'])
                write_json(out/f'timing-{strategy}-{seed}.json',timed)
                if candidate is not model: model.to('cuda')
        print(a.model,strategy,seed,len(rows),'rows',flush=True)
        if candidate is not model: del candidate
    report=summary_ci(rows,cfg); write_json(out/'summary.json',{'mode':'smoke' if a.smoke else 'formal_subset','results':report,'wall_seconds':time.perf_counter()-begin,'calibration_seconds':calibration_seconds,'peak_allocated_bytes':max(overall_peak,torch.cuda.max_memory_allocated()),'peak_scope':'evaluation harness, reference model, calibration; per-method inference peaks in timing files','errors':sum(r['status']!='ok' for r in rows),'gpu_hours_upper_bound':(time.perf_counter()-begin)/3600})
    if a.smoke:
        full=[r for r in rows if r['task']==lm_label and r['status']=='ok']; la=[r for r in rows if r['task']=='lambada' and r['status']=='ok']; assert len(full)==len(test) and len(la)==len(task); 
        if test: assert np.mean([r['nll'] for r in full])<math.log(200)
        if task: assert sum(r['correct'] for r in la)>0,'LAMBADA competence insufficient'
if __name__=='__main__': main()
