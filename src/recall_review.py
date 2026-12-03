"""Fixed-width four-label retrieval benchmark, independent family statistics."""
import argparse,copy,hashlib,json,math,os,subprocess,time
from pathlib import Path
import numpy as np
import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from review_provenance import ROOT,capture,write,seal

def load(split,cfg):
 root=ROOT/cfg['data_root'];p=root/(split+'.jsonl');m=json.loads((root/(split+'-manifest.json')).read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==m['file_sha256'];rows=[json.loads(s) for s in p.read_text().splitlines()];assert len(rows)==m['rows'];ids=set()
 for r in rows:
  assert r['id'] not in ids;ids.add(r['id'])
  for k,v in [('tokens','input_sha256'),('null_tokens','null_sha256')]:assert hashlib.sha256(json.dumps(r[k],separators=(',',':')).encode()).hexdigest()==r[v]
 return rows,m

def exclusivity():
 q=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
 if q.returncode or sum(s.strip().isdigit() for s in q.stdout.splitlines())!=1:raise RuntimeError('Cannot establish exclusive GPU use; partial rows preserved')

from recall_statistics import cluster_ci,summarize

def candidate(base,strategy,cfg,cal):
 if strategy=='full':return base.to(cfg['device'])
 m=copy.deepcopy(base).to(cfg['device']);n=len(m.backbone.layers);anchors={j for x in [0,1,5,15,20,21,22,23] for j in range(x*(n//24),(x+1)*(n//24))}
 for i,layer in enumerate(m.backbone.layers):
  mix=layer.mixer;h=mix.nheads;k=h if strategy=='anchor' and i in anchors else h-(3 if strategy=='anchor' else 2)
  if strategy in ['gradient','anchor']:order=cal['orders'][i]
  elif strategy.startswith('random-'):order=torch.randperm(h,generator=torch.Generator().manual_seed(int(strategy.split('-')[1])*1000+i)).tolist()
  else:order=list(range(h))
  assert set(order)==set(range(h));layer.mixer=ElasticMamba2HeadBlock(mix).eval();layer.mixer.set_active_head_indices(sorted(order[:k]))
 assert sum(layer.mixer.default_active_head_indices.numel() for layer in m.backbone.layers)==sum(layer.mixer.nheads-2 for layer in m.backbone.layers)
 return m

def evaluate(m,row,null=False):
 tokens=row['null_tokens'] if null else row['tokens'];ids=torch.tensor(tokens,device='cuda')[None];y=m(ids,num_last_tokens=1).logits[0,-1].float();small=y[row['label_ids']];lp=y.double().log_softmax(-1);restricted=small.double().log_softmax(-1);target=row['target_index'];prediction=int(small.argmax());return {'prediction_index':prediction,'unrestricted_prediction_token_id':int(y.argmax()),'target_token_id':row['label_ids'][target],'candidate_label_ids':row['label_ids'],'four_label_logits':small.double().tolist(),'global_logsumexp':float(torch.logsumexp(y.double(),-1)),'target_logit':float(y[row['label_ids'][target]]),'correct':int(prediction==target),'unrestricted_correct':int(int(y.argmax())==row['label_ids'][target]),'answer_nll':float(-lp[row['label_ids'][target]]),'four_label_logprobs':restricted.tolist(),'wrong_label_correct':int(prediction==(target+1)%4),'last_value_correct':int(row['last_value_index']==target),'input_tokens':len(tokens)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/recall-review.json');p.add_argument('--mode',choices=['validation','test'],required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--selection');p.add_argument('--strategies',nargs='+');p.add_argument('--resume',action='store_true');p.add_argument('--model-gate',default='results/private/review-model-v1/summary.json');p.add_argument('--gradient-gate');p.add_argument('--calibration-file');a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
 if out.exists() and not a.resume:raise RuntimeError('Fresh output required; use --resume only with identical source/protocol')
 out.mkdir(parents=True,exist_ok=True);rows,manifest=load(a.mode,cfg);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_device(torch.device(cfg['device']).index or 0);torch.set_grad_enabled(False)
 if os.getenv('STATE_DEBT_SCAN_PRECISION')!=cfg['scan_precision_profile'] or os.getenv('TRITON_F32_DEFAULT')!='ieee':raise RuntimeError('Frozen precision environment mismatch')
 gate=ROOT/a.model_gate;g=json.loads(gate.read_text());assert g['status']=='PASS';gate_prov=json.loads((gate.parent/'provenance.json').read_text());assert all(v['module']=='ssd_precision_cuda' for v in gate_prov['active_combined_forward_bindings'].values())
 gate_seal=json.loads((gate.parent/'seal.json').read_text());assert hashlib.sha256(gate.read_bytes()).hexdigest()==gate_seal['files']['summary.json']['sha256']
 from scan_precision import enable
 enable();_ownership_probe=torch.empty(1,device='cuda');torch.cuda.synchronize();exclusivity()
 cal_path=a.calibration_file or cfg['calibration_orders'][a.model];cal=json.loads((ROOT/cal_path).read_text());strategies=['full'] if a.mode=='validation' else (a.strategies or ['full','static_prefix']+['random-'+str(s) for s in cfg['mask_seeds']]+['gradient','anchor']);assert strategies[0]=='full'
 files=[a.config,cfg['data_root']+'/'+a.mode+'.jsonl',cfg['data_root']+'/'+a.mode+'-manifest.json',cal_path,a.model_gate,str((gate.parent/'provenance.json').relative_to(ROOT))]
 if a.mode=='test':
  if not a.selection:raise ValueError('Test requires frozen validation-only selection')
  selection=json.loads((ROOT/a.selection).read_text());assert selection['status']=='QUALIFIED';assert all(r['facts']==selection['facts'] and r['context_tokens'] in selection['context_tokens'] for r in rows);files.append(a.selection)
  if any(s in strategies for s in ['gradient','anchor']):
   if cal.get('gradient_path_status')!='VERIFIED_NATIVE_PLUS_FP64_MIXER_VJP':raise RuntimeError('Fresh verified calibration required for this review')
   cal_dir=(ROOT/cal_path).parent;cal_summary=cal_dir/'summary.json';assert json.loads(cal_summary.read_text())['status']=='PASS';cal_seal=json.loads((cal_dir/'seal.json').read_text());assert hashlib.sha256((ROOT/cal_path).read_bytes()).hexdigest()==cal_seal['files']['calibration.json']['sha256']
   files += [str((cal_dir/f).relative_to(ROOT)) for f in ['summary.json','provenance.json','seal.json']]
   if a.gradient_gate:assert json.loads((ROOT/a.gradient_gate).read_text())['fp64_cumsum_passed'];files.append(a.gradient_gate)
   elif cal.get('gradient_path_status')!='VERIFIED_REFERENCE':raise RuntimeError('Gradient/Anchor blocked until native backward or reference calibration is verified')
 run_config={**cfg,**vars(a),'effective_calibration_file':cal_path,'effective_strategies':strategies,'metric_dtype':'float64 postprocess of FP32 model logits','model_gate_environment_note':'Actual recorded forward bindings prove fp64_cumsum; original environment field is preserved separately.'}
 now=capture(run_config,files=files,models=[a.model,'gpt-neox-20b']);now['execution_options']={'resume_requested':a.resume};now['protocol_sha256']=hashlib.sha256(json.dumps({k:v for k,v in run_config.items() if k!='resume'},sort_keys=True).encode()).hexdigest()
 if (out/'provenance.json').exists():
  previous=json.loads((out/'provenance.json').read_text());assert now['git_commit']==previous['git_commit'] and now['protocol_sha256']==previous['protocol_sha256'] and now['critical_file_sha256']==previous['critical_file_sha256'] and now['artifact_sha256']==previous['artifact_sha256'],'Resume source/protocol drift'
  attempt=len(list(out.glob('attempt-provenance-*.json')))+1;write(out/f'attempt-provenance-{attempt}.json',now)
 else:write(out/'provenance.json',now)
 m=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/a.model),device=cfg['device'],dtype=getattr(torch,cfg['dtype'])).eval()
 for layer in m.backbone.layers:layer.mixer.chunk_size=cfg['chunk_size']
 assert len(cal['orders'])==len(m.backbone.layers);recorded=[];base={};start=time.perf_counter();resources={}
 for strategy in strategies:
  current=candidate(m,strategy,cfg,cal);torch.cuda.reset_peak_memory_stats();wall=time.perf_counter();journal=out/'rows'/strategy;journal.mkdir(parents=True,exist_ok=True);evaluated=0;reused=0;head_budget=sum((layer.mixer.default_active_head_indices.numel() if isinstance(layer.mixer,ElasticMamba2HeadBlock) else layer.mixer.nheads) for layer in current.backbone.layers)
  for i,row in enumerate(rows):
   destination=journal/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
   if destination.exists():
    reused+=1
    r=json.loads(destination.read_text());assert r['id']==row['id'] and r['strategy']==strategy and r['input_sha256']==row['input_sha256'];recorded.append(r)
    if strategy=='full':base[row['id']]=r
    continue
   if i%32==0:
    exclusivity()
    if time.perf_counter()-start>cfg['budget_gpu_hours']*3600:raise RuntimeError('Budget exhausted; partial evidence retained')
   r={k:row[k] for k in ['id','family_id','variant','facts','context_tokens','input_sha256','null_sha256','target_index','target_slot','template']};r.update(strategy=strategy,head_budget=head_budget,**evaluate(current,row))
   if strategy=='full':r['null_correct']=evaluate(current,row,null=True)['correct'];base[row['id']]=r
   else:
    ref=np.array(base[row['id']]['four_label_logprobs']);lp=np.array(r['four_label_logprobs']);r['kl_four_label']=float((np.exp(ref)*(ref-lp)).sum())
   assert all(math.isfinite(v) for v in [r['answer_nll'],*r['four_label_logprobs'],r.get('kl_four_label',0)])
   temporary=destination.with_suffix('.tmp');write(temporary,r);os.replace(temporary,destination);recorded.append(r);evaluated+=1
   if i%128==0:print(a.model,a.mode,strategy,i+1,'/',len(rows),flush=True)
  torch.cuda.synchronize();resources[strategy]={'wall_seconds_this_attempt':time.perf_counter()-wall,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'examples_total':len(rows),'evaluated_this_attempt':evaluated,'reused_rows':reused,'note':'Quality plus Full null control, not decode latency. Resumed rows skipped; controller records every failed/restarted attempt wall.'}
  if current is m:m.to('cpu')
  else:del current
  torch.cuda.empty_cache();write(out/'partial-summary.json',summarize(recorded,cfg))
 (out/'raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in recorded));write(out/'summary.json',{'mode':a.mode,'model':a.model,'results':summarize(recorded,cfg),'wall_seconds_this_attempt':time.perf_counter()-start,'resources':resources,'raw_rows':len(recorded),'strategies':strategies,'test_selection_hash':hashlib.sha256((ROOT/a.selection).read_bytes()).hexdigest() if a.selection else None,'no_dynamic_width_or_state_recovery':True});seal(out)
if __name__=='__main__':main()
