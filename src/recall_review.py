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

def cluster_ci(values,seed=20261203,count=2000):
 x=np.asarray(values,dtype=np.float64);rng=np.random.default_rng(seed);means=np.array([x[rng.integers(0,len(x),len(x))].mean() for _ in range(count)]);return np.quantile(means,[.025,.975]).tolist()

def summarize(rows,cfg):
 out={};base={r['id']:r for r in rows if r['strategy']=='full'}
 cells=sorted({(r['facts'],r['context_tokens']) for r in rows})
 for strategy in sorted({r['strategy'] for r in rows}):
  for cell in cells:
   rs=[r for r in rows if r['strategy']==strategy and (r['facts'],r['context_tokens'])==cell];families={}
   for r in rs:families.setdefault(r['family_id'],[]).append(r)
   assert all(len(v)==2 and {r['variant'] for r in v}=={0,1} for v in families.values())
   av=[np.mean([r['correct'] for r in v]) for v in families.values()];delta=[np.mean([r['correct']-base[r['id']]['correct'] for r in v]) for v in families.values()]
   item={'families':len(families),'rows':len(rs),'four_label_accuracy':float(np.mean(av)),'accuracy_ci95_family_bootstrap':cluster_ci(av,count=cfg['bootstrap_resamples']),'paired_delta_accuracy_ci95':cluster_ci(delta,count=cfg['bootstrap_resamples']),'pair_both_correct':float(np.mean([all(r['correct'] for r in v) for v in families.values()])),'unrestricted_next_token_accuracy':float(np.mean([r['unrestricted_correct'] for r in rs])),'answer_nll_full_vocabulary':float(np.mean([r['answer_nll'] for r in rs])),'continuation_nll_window':1,'visible_value_guess':1/cell[0],'uniform_four_label_chance':.25,'last_value_heuristic_accuracy':float(np.mean([r['last_value_correct'] for r in rs])),'wrong_label_control_accuracy':float(np.mean([r['wrong_label_correct'] for r in rs])),'kl_four_label_full_to_candidate':float(np.mean([r.get('kl_four_label',0) for r in rs])),'top1_four_label_agreement':float(np.mean([r['prediction_index']==base[r['id']]['prediction_index'] for r in rs]))}
   if strategy=='full':
    null=[np.mean([r['null_correct'] for r in v]) for v in families.values()];gain=[a-b for a,b in zip(av,null)];item.update(unanswerable_query_accuracy=float(np.mean(null)),paired_gain_over_null_ci95=cluster_ci(gain,count=cfg['bootstrap_resamples']))
   out[f'{strategy}/facts{cell[0]}/context{cell[1]}']=item
 return out

def candidate(base,strategy,cfg,cal):
 if strategy=='full':return base.to(cfg['device'])
 m=copy.deepcopy(base).to(cfg['device']);n=len(m.backbone.layers);anchors={j for x in [0,1,5,15,20,21,22,23] for j in range(x*(n//24),(x+1)*(n//24))}
 for i,layer in enumerate(m.backbone.layers):
  mix=layer.mixer;h=mix.nheads;k=h if strategy=='anchor' and i in anchors else h-(3 if strategy=='anchor' else 2)
  if strategy in ['gradient','anchor']:order=cal['orders'][i]
  elif strategy.startswith('random-'):order=torch.randperm(h,generator=torch.Generator().manual_seed(int(strategy.split('-')[1])*1000+i)).tolist()
  else:order=list(range(h))
  assert set(order)==set(range(h));layer.mixer=ElasticMamba2HeadBlock(mix).eval();layer.mixer.set_active_head_indices(sorted(order[:k]))
 return m

def evaluate(m,row,null=False):
 tokens=row['null_tokens'] if null else row['tokens'];ids=torch.tensor(tokens,device='cuda')[None];y=m(ids,num_last_tokens=1).logits[0,-1].float();small=y[row['label_ids']];lp=y.log_softmax(-1);restricted=small.double().log_softmax(-1);target=row['target_index'];prediction=int(small.argmax());return {'prediction_index':prediction,'correct':int(prediction==target),'unrestricted_correct':int(int(y.argmax())==row['label_ids'][target]),'answer_nll':float(-lp[row['label_ids'][target]]),'four_label_logprobs':restricted.tolist(),'wrong_label_correct':int(prediction==(target+1)%4),'last_value_correct':int(row['last_value_index']==target),'input_tokens':len(tokens)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/recall-review.json');p.add_argument('--mode',choices=['validation','test'],required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--selection');p.add_argument('--strategies',nargs='+');a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
 if out.exists():raise RuntimeError('Fresh output required; never overwrite existing results')
 out.mkdir(parents=True);rows,manifest=load(a.mode,cfg);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_device(torch.device(cfg['device']).index or 0);torch.set_grad_enabled(False)
 if os.getenv('STATE_DEBT_SCAN_PRECISION')!=cfg['scan_precision_profile'] or os.getenv('TRITON_F32_DEFAULT')!='ieee':raise RuntimeError('Frozen precision environment mismatch')
 from scan_precision import enable
 enable()
 files=[a.config,cfg['data_root']+'/'+a.mode+'.jsonl',cfg['data_root']+'/'+a.mode+'-manifest.json',cfg['calibration_orders'][a.model]]
 if a.mode=='test':
  if not a.selection:raise ValueError('Test requires frozen validation-only selection')
  selection=json.loads((ROOT/a.selection).read_text());assert selection['status']=='QUALIFIED';assert all(r['facts']==selection['facts'] and r['context_tokens'] in selection['context_tokens'] for r in rows);files.append(a.selection)
 write(out/'provenance.json',capture({**cfg,**vars(a)},files=files,models=[a.model,'gpt-neox-20b']));m=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/a.model),device=cfg['device'],dtype=getattr(torch,cfg['dtype'])).eval()
 for layer in m.backbone.layers:layer.mixer.chunk_size=cfg['chunk_size']
 cal=json.loads((ROOT/cfg['calibration_orders'][a.model]).read_text());assert len(cal['orders'])==len(m.backbone.layers)
 strategies=['full'] if a.mode=='validation' else (a.strategies or ['full','static_prefix']+['random-'+str(s) for s in cfg['mask_seeds']]+['gradient','anchor'])
 assert strategies[0]=='full';recorded=[];base={};start=time.perf_counter();resources={}
 for strategy in strategies:
  current=candidate(m,strategy,cfg,cal);torch.cuda.reset_peak_memory_stats();wall=time.perf_counter()
  for i,row in enumerate(rows):
   if i%32==0:
    exclusivity()
    if time.perf_counter()-start>cfg['budget_gpu_hours']*3600:raise RuntimeError('Budget exhausted; partial evidence retained')
   r={k:row[k] for k in ['id','family_id','variant','facts','context_tokens','input_sha256','null_sha256','target_index','target_slot','template']};r.update(strategy=strategy,**evaluate(current,row))
   if strategy=='full':r['null_correct']=evaluate(current,row,null=True)['correct'];base[row['id']]=r
   else:
    ref=np.array(base[row['id']]['four_label_logprobs']);lp=np.array(r['four_label_logprobs']);r['kl_four_label']=float((np.exp(ref)*(ref-lp)).sum())
   assert all(math.isfinite(v) for v in [r['answer_nll'],*r['four_label_logprobs'],r.get('kl_four_label',0)])
   recorded.append(r)
   with (out/'raw.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   if i%128==0:print(a.model,a.mode,strategy,i+1,'/',len(rows),flush=True)
  torch.cuda.synchronize();resources[strategy]={'wall_seconds':time.perf_counter()-wall,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'examples':len(rows),'note':'Quality evaluation plus Full unanswerable-query control; not optimized decode timing. Parameter weights only for the currently evaluated model are resident; no persistent decode state cache.'}
  if current is m:m.to('cpu')
  else:del current
  torch.cuda.empty_cache();write(out/'partial-summary.json',summarize(recorded,cfg))
 write(out/'summary.json',{'mode':a.mode,'model':a.model,'results':summarize(recorded,cfg),'wall_seconds':time.perf_counter()-start,'resources':resources,'raw_rows':len(recorded),'strategies':strategies,'test_selection_hash':hashlib.sha256((ROOT/a.selection).read_bytes()).hexdigest() if a.selection else None,'no_dynamic_width_or_state_recovery':True});seal(out)
if __name__=='__main__':main()
