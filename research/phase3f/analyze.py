"""CPU-only paired statistics; independent family/document units, frozen thresholds."""
import collections,hashlib,json,math,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'research/phase3e')]
from analysis_core import estimate as _estimate,spearman
def estimate(values,**kw):return _estimate(values,seed=1072031,**kw)
RAW=ROOT/'results/phase3f'
def read(p):return json.loads((RAW/p).read_text())
def cluster(rs,key):
 d=collections.defaultdict(list)
 seen=set()
 for r in rs:
  assert r['id'] not in seen,'Duplicate/resume record inflation';seen.add(r['id']);d[r.get('family_id',r['id'])].append(r[key])
 return {k:float(np.mean(v)) for k,v in d.items()}
def paired(a,b,key):
 x,y=cluster(a,key),cluster(b,key);assert set(x)==set(y) and x;return np.array([x[k]-y[k] for k in sorted(x)])
def subset(rs,model,task,delay=None,query=1):return [r for r in rs if r['model']==model and r['task']==task and (delay is None or r.get('delay')==delay) and r.get('query_number',1)==query]
def summaries(rs):
 result={};alpha=.05/(max(20,len({r['model'] for r in rs}))*3)
 for model in sorted({r['model'] for r in rs}):
  w=subset(rs,model,'wiki');fw=subset(rs,'full','wiki');entry={}
  if w:
   entry['nll']=estimate([r['nll'] for r in w]);entry['ppl']=math.exp(entry['nll']['mean']);entry['delta_nll_full']=estimate(paired(w,fw,'nll'),alpha=alpha,one_sided=True)
  entry['memory']={}
  for task in ('color','digit'):
   entry['memory'][task]={}
   for delay in (32,128,512):
    rr=subset(rs,model,task,delay);ff=subset(rs,'full',task,delay)
    if not rr:continue
    d={'accuracy':estimate(list(cluster(rr,'correct').values())),'correct':sum(r['correct'] for r in rr),'rows':len(rr),'answer_probability':estimate(list(cluster(rr,'answer_probability').values())),'accuracy_delta_full':estimate(paired(rr,ff,'correct'),alpha=alpha,one_sided=True)};entry['memory'][task][str(delay)]=d
   qq=subset(rs,model,task,128,query=2)
   if qq:entry['memory'][task]['query2-128']={'accuracy':estimate(list(cluster(qq,'correct').values())),'correct':sum(r['correct'] for r in qq),'rows':len(qq)}
  lam=subset(rs,model,'lambada')
  if lam:entry['lambada']={'correct':sum(r['correct'] for r in lam),'rows':len(lam),'accuracy':estimate([r['correct'] for r in lam])}
  entry['usable']=bool(w) and entry['delta_nll_full']['ci'][1]<=.1 and all(entry['memory'][t].get('128',{}).get('accuracy_delta_full',{}).get('ci',[-1])[0]>=-.05 for t in ('color','digit'));result[model]=entry
 return result

def main():
 assert read('integrity-v1.json')['status']=='PASS','Original source/seal audit required';out=RAW/'analysis-v1';out.mkdir(exist_ok=False);rs=read('confirmation-v1/rows.json');result={'confirmation':summaries(rs),'comparisons':[]}
 for a,b in [('train-B-joint-lm','train-A-gradient-lm'),('train-C-gradient-memory','train-A-gradient-lm'),('train-D-joint-memory','train-C-gradient-memory')]:
  if not subset(rs,a,'wiki') or not subset(rs,b,'wiki'):continue
  d={'candidate':a,'reference':b,'nll_delta':estimate(paired(subset(rs,a,'wiki'),subset(rs,b,'wiki'),'nll'),alpha=.05/9)}
  for task in ('color','digit'):
   x=estimate(paired(subset(rs,a,task,128),subset(rs,b,task,128),'correct'),alpha=.05/9);d[task+'_accuracy_delta']=x;d[task+'_gain_pass']=x['mean']>=.05 and x['ci'][0]>0 and d['nll_delta']['ci'][1]<=.1
  result['comparisons'].append(d)
 axis_run=next((n for n in ('multi-axis-v3','multi-axis-v2','multi-axis-v1') if (RAW/n/'seal.json').exists()),'multi-axis-v1')
 if (RAW/axis_run/'seal.json').exists():
  mr=read(axis_run+'/rows.json');result['multi_axis_discovery']=summaries(mr);result['multi_axis_gates']=read(axis_run+'/gates.json');result['multi_axis_source_run']=axis_run
 for name in ('train-A-gradient-lm','train-B-joint-lm','train-anchor-lm','train-full-lm','train-C-gradient-memory','train-D-joint-memory','train-full-memory','train-gradient-staged','train-anchor-memory'):
  p=RAW/name/'summary.json'
  if p.exists():result.setdefault('training',{})[name]=json.loads(p.read_text())
 causal_run='causal-v2' if (RAW/'causal-v2/seal.json').exists() else 'causal-v1'
 ca=read(causal_run+'/rows.json') if (RAW/causal_run/'seal.json').exists() else [];result['causal']=[];result['causal_acceptance']=read(causal_run+'/summary.json') if ca else {'status':'BLOCKED'}
 for key in sorted({(r['task'],r['role'],r.get('boundary',''),r.get('layer',-1),r.get('group',''),r.get('component','')) for r in ca}):
  task,role,bd,layer,group,component=key;part=[r for r in ca if (r['task'],r['role'],r.get('boundary',''),r.get('layer',-1),r.get('group',''),r.get('component',''))==key];delta=[r['answer_probability']-r['corrupt']['answer_probability'] for r in part];result['causal'].append({'task':task,'role':role,'boundary':bd,'layer':layer,'group':group,'component':component,'probability_gain':estimate(delta),'clean_probability':float(np.mean([r['clean']['answer_probability'] for r in part])),'corrupt_probability':float(np.mean([r['corrupt']['answer_probability'] for r in part])),'scope':'Exploratory per-family descriptive interval, not multiplicity-corrected causal discovery.'})
 result['execution']=[]
 for p in RAW.glob('execution-*/summary.json'):
  s=json.loads(p.read_text());rr=json.loads((p.parent/'rows.json').read_text());result['execution'].append({k:s[k] for k in ('engine','heads','batch','storage','cache_bytes','cold_prefill_seconds','capture_seconds','peak_allocated_bytes')}|{'graph_request_ms':estimate([r['request_seconds']*1000 for r in rr if r['mode']=='graph']),'eager_request_ms':estimate([r['request_seconds']*1000 for r in rr if r['mode']=='eager']),'peak_reserved_bytes':max(r['reserved_bytes'] for r in rr),'warm_ttft_ms':estimate([v*1000 for v in s['warm_ttft_seconds']]),'graph_tpot_ms':estimate([v*1000 for v in json.loads((p.parent/'tpot-graph.json').read_text())]),'eager_tpot_ms':estimate([v*1000 for v in json.loads((p.parent/'tpot-eager.json').read_text())])})
 result['numerics']={}
 for name in ('gradient-ladder-v1','bf16-fp32-state-v3','full-fp64-vjp-v1','local-all-vjp-v1','causal-numerical-v1'):
  if (RAW/name/'summary.json').exists():result['numerics'][name]={'summary':read(name+'/summary.json'),'rows':read(name+'/rows.json')}
 ev=[json.loads(s) for p in RAW.glob('queue-*/events.jsonl') for s in p.read_text().splitlines()];exits=[r for r in ev if r['event']=='exit'];te=[json.loads(s) for s in (RAW/'telemetry.jsonl').read_text().splitlines()];te=[r for r in te if 'utilization_percent' in r];result['resources']={'exclusive_process_wall_seconds':sum(r['seconds'] for r in exits),'queue_exits':len(exits),'nonzero_exits':sum(r['returncode']!=0 for r in exits),'contention_exits':sum(r['contention'] for r in exits),'guard_wait_seconds':sum(r['wait_seconds'] for r in ev if r['event']=='start'),'telemetry_samples':len(te),'partial_covered_utilization_integral_seconds':sum((b['unix_time']-a['unix_time'])*a['utilization_percent']/100 for a,b in zip(te,te[1:]) if b['unix_time']-a['unix_time']<5),'sampled_peak_mib':max(r['memory_used_mib'] for r in te),'scope':'Process wall includes compile/CPU; telemetry starts after discovery/part of gate, never extrapolated to complete GPU active time.'}
 result['trained_storage']=[]
 if (RAW/'trained-storage-v1/seal.json').exists():
  tr=read('trained-storage-v1/rows.json')
  if (RAW/'trained-storage-gate-v1/seal.json').exists():
   gr=read('trained-storage-gate-v1/rows.json');bad={(x['model'],x['task'],x['family_id']) for x in gr if not x['pass']};result['trained_storage_acceptance']={**read('trained-storage-gate-v1/summary.json'),'rejected_pairs':[list(x) for x in sorted(bad)]};tr=[x for x in tr if (x['model'],x['task'],x['family_id']) not in bad]
  else:result['trained_storage_acceptance']={'status':'BLOCKED','scope':'Missing both-trajectory companion gate'};tr=[]
  for key in sorted({(r['model'],r['task'],r['layer'],r['component']) for r in tr if r['role']=='storage'}):
   model,task,layer,component=key;part=[r for r in tr if r['role']=='storage' and (r['model'],r['task'],r['layer'],r['component'])==key];result['trained_storage'].append({'model':model,'task':task,'layer':layer,'component':component,'gain':estimate([r['probability']-r['corrupt']['probability'] for r in part]),'scope':'Four discovery families/task, common original2Heads, not independent confirmation.'})
 result['target_write']=[]
 if (RAW/'target-write-v1/seal.json').exists():
  tw=read('target-write-v1/rows.json')
  for key in sorted({(r['task'],r['layer'],r['group'],r['site'],r['kind']) for r in tw}):
   part=[r for r in tw if (r['task'],r['layer'],r['group'],r['site'],r['kind'])==key];task,layer,group,site,kind=key;result['target_write'].append({'task':task,'layer':layer,'group':group,'site':site,'kind':kind,'gain':estimate([r['gain'] for r in part]),'scope':'Four discovery families; norm-matched control, descriptive only.'})
 result['matmamba']={}
 if (RAW/'matmamba-v1/seal.json').exists():
  rr=read('matmamba-v1/rows.json')
  for task in ('color','digit'):
   result['matmamba'][task]={}
   for delay in (32,128,512):
    result['matmamba'][task][str(delay)]={}
    for level in (1,2):
     part=[r for r in rr if r['task']==task and r['delay']==delay and r.get('query_number',1)==1 and r['level']==level];result['matmamba'][task][str(delay)][str(level)]={'correct':sum(r['correct'] for r in part),'rows':len(part),'accuracy':estimate(list(cluster(part,'correct').values()))}
 result['analysis_provenance']={'source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'dependency_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['research/phase3e/analysis_core.py','research/phase3f/CONFIRMATION_LOCK.json','research/phase3f/PROTOCOL.md']},'numpy':np.__version__,'seed':1072031,'bootstrap_draws':10000,'source_json_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl') and out not in p.parents and 'sync' not in p.relative_to(RAW).parts},'scope':'CPU derived statistics only. Original experiment provenance/seals separate. No model/test tuning.'}
 text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n';(out/'analysis.json').write_text(text);(ROOT/'research/phase3f/analysis.json').write_text(text);(out/'summary.json').write_text(json.dumps({'status':'PASS','scope':'Frozen CPU paired analysis, does not turn numerical failures into scientific pass.'}));files={str(p.relative_to(out)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in out.iterdir() if p.is_file()};(out/'seal.json').write_text(json.dumps({'files':files},indent=2));print('CPU statistics done')
if __name__=='__main__':main()
