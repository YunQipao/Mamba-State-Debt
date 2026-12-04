"""Descriptive summaries from sealed pilot records; no confirmation claims."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'results/phase3c';OUT=ROOT/'research/phase3c'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(v):return float(np.mean(v))
def med(v):return float(np.median(v))
def ci(v):
 a=np.asarray(v);r=np.random.default_rng(734219)
 q=np.quantile(a[r.integers(len(a),size=(20000,len(a)))].mean(1),[.025,.975])
 return {'mean':mean(a),'ci95_unadjusted':q.tolist(),'units':len(a)}
def verify(path):
 s=read(path/'seal.json')
 assert {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p.name!='seal.json' and not p.name.startswith('._')}==set(s['files'])
 for name,h in s['files'].items():assert sha(path/name)==h['sha256'],str(path/name)
 p=read(path/'provenance.json')
 for name,item in p['artifact_sha256'].items():
  if name.startswith('research/') or name.startswith('research-redesign/'):
   content=subprocess.check_output(['git','-C',str(ROOT),'show',p['git_commit']+':'+name])
   assert hashlib.sha256(content).hexdigest()==item['sha256'],name
 return {'seal_sha256':sha(path/'seal.json'),'source_commit':p['git_commit'],'config_sha256':p['config_sha256']}

report={'scope':'Exploratory previously viewed data, unadjusted document bootstrap for suffix/random; temporal timing repeats are not independent samples. No new held-out confirmation.',
 'source_sha256':sha(Path(__file__)),'analysis_source_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'models':{},'evidence':{}}
for model in ('130m','370m'):
 for name in ('efficiency','suffix','generation','dynamic-graph','random-allocation'):
  path=RAW/f'{name}-{model}';report['evidence'][path.name]=verify(path)
 r=read(RAW/f'efficiency-{model}/rows.json');eff=[];fail=[]
 for x in r:
  if x['status']!='PASS':fail.append({k:x[k] for k in ('dtype','batch','width','error')});continue
  z={k:x[k] for k in ('dtype','batch','width','state_bytes','tier_bytes','pack_seconds')};z['timing']={}
  for name,t in x['timing'].items():
   z['timing'][name]={'capture_seconds':t['capture_seconds'],'modes':{}}
   for mode,values in t['modes'].items():
    v=[q['wall_seconds']*1000/16 for q in values]
    z['timing'][name]['modes'][mode]={'median_ms':med(v),'min_ms':min(v),'max_ms':max(v),'tokens_per_second':1000*x['batch']/med(v),
      'peak_allocated_bytes':max(q['peak_allocated'] for q in values),'individual_ms':v}
  eff.append(z)
 for x in eff:
  full=next(z for z in eff if z['dtype']==x['dtype'] and z['batch']==x['batch'] and z['width']==1.)
  for mode,t in x['timing']['packed']['modes'].items():
   f=full['timing']['packed']['modes'][mode]
   t['gain_vs_packed_full']=1-t['median_ms']/f['median_ms']
   t['all_repeats_faster']=all(a<b for a,b in zip(t['individual_ms'],f['individual_ms']))
 sr=read(RAW/f'suffix-{model}/rows.json');suffix={}
 for policy in sr[0]['quality']:
  suffix[policy]={w:ci([x['quality'][policy][w] for x in sr]) for w in ('delta_w8','delta_w32')}
 suffix['median_restore_ms']={k:1000*med([med([v[k]['wall_seconds'] for v in x['timing_repeats']]) for x in sr]) for k in ('suffix','full_gap')}
 suffix['recording_difference_ms']=ci([1000*(x['recorded_gap']['wall_seconds']-x['unrecorded_gap']['wall_seconds']) for x in sr])
 suffix['memory']={k:v for k,v in sr[0].items() if k.endswith('_bytes')}
 suffix['max_state_relative_l2']=max(z['relative_l2'] for x in sr for p in x['checks'].values() for z in p)
 gr=read(RAW/f'generation-{model}/generation.json');rr=read(RAW/f'generation-{model}/recall.json')
 generation={k:ci([x[k] for x in gr]) for k in ('gap_token_agreement','full_trajectory_suffix_agreement','natural_vs_exact_suffix_agreement')}
 generation['recall']={p:{k:sum(x['strategies'][p][k] for x in rr) for k in ('greedy_correct','four_choice_correct')} for p in ('full','natural')}
 generation['recall_variants']=len(rr);generation['recall_families']=len({x['family_id'] for x in rr})
 dr=read(RAW/f'dynamic-graph-{model}/measurements.json');dynamic={'quality_first_document':dr['quality_first_document'],'memory':{k:v for k,v in dr.items() if k.endswith('_bytes')},
   'capture_seconds':dr['capture_seconds'],'prefill_cold_first_seconds':dr['prefill'][0]['wall_seconds'],'prefill_warm_repeats':2,'prefill_median_ms':1000*med([v['wall_seconds'] for v in dr['prefill'][1:]]),'policies':{}}
 for policy in ('full','natural','recompute'):
  v=[t for t in dr['timing'] if t['policy']==policy];ms=[t['time']['wall_seconds']*1000 for t in v]
  dynamic['policies'][policy]={'hot_gap_post_median_ms':med(ms),'range_ms':[min(ms),max(ms)],
   'estimated_request_ms':med(ms)+dynamic['prefill_median_ms'],
   'components_ms':{k:med([x['parts'][k]['wall_seconds']*1000 for x in v]) for k in v[0]['parts']},'individual_ms':ms,
   'peak_allocated_bytes':max(x['peak_allocated'] for x in v)}
 full=dynamic['policies']['full']
 for x in dynamic['policies'].values():x['estimated_request_gain']=1-x['estimated_request_ms']/full['estimated_request_ms']
 old=read(ROOT/f'results/redesign/ab-{model}/rows.json');rand=read(RAW/f'random-allocation-{model}/rows.json')
 by={r['id']:r for r in old if r['policy']=='gradient'}
 for x in rand:
  y=by[x['id']];assert x['input_sha256']==y['input_sha256'];assert x['head_tokens_removed']==y['head_tokens_removed']
  assert np.allclose(x['full_gap_nll'],y['full_gap_nll'],atol=.002,rtol=.0002)
  assert np.allclose(x['full_post_nll'],y['full_post_nll'],atol=.002,rtol=.0002)
  for k in ('full_gap_nll','full_post_nll'):
   xx,yy=np.array(x[k]),np.array(y[k]);assert np.linalg.norm(xx-yy)/max(np.linalg.norm(yy),1e-12)<2e-5
 internal=rand[4:];random={}
 for name,window in [('gap',128),('w8',8)]:
  def loss(x):return mean(np.array(x['gap_nll'])-x['full_gap_nll']) if name=='gap' else mean(np.array(x['post_nll']['natural'][:window])-x['full_post_nll'][:window])
  random[name]={'delta_full':ci([loss(x) for x in internal]),'minus_gradient':ci([loss(x)-loss(by[x['id']]) for x in internal])}
 report['models'][model]={'efficiency':eff,'gate_failures':fail,'suffix':suffix,'generation':generation,'dynamic':dynamic,'random':random}
events=[]
for p in RAW.glob('queue-*/events.jsonl'):events += [json.loads(s) for s in p.read_text().splitlines()]
telemetry=[json.loads(s) for s in (RAW/'telemetry.jsonl').read_text().splitlines()];telemetry=[s for s in telemetry if s.get('status')=='ok']
covered=active=0
for x,y in zip(telemetry,telemetry[1:]):
 dt=min(y['unix_time']-x['unix_time'],3)
 if x['gpu_process_count']==1:covered+=dt;active+=dt*x['utilization_percent']/100
report['resources']={'queue_wall_seconds':sum(e['seconds'] for e in events if e['event']=='exit'),
 'guard_wait_seconds':sum(e['wait_seconds'] for e in events if e['event']=='start'),
 'application_failures':sum(bool(e['returncode']) for e in events if e['event']=='exit'),
 'contention_exits':sum(e['contention'] for e in events if e['event']=='exit'),
 'single_process_sampled_seconds':covered,'nvml_active_equivalent_seconds_estimate':active,
 'sampled_peak_gpu_mib':max(s['memory_used_mib'] for s in telemetry),
 'raw_bytes':sum(p.stat().st_size for p in RAW.rglob('*') if p.is_file() and not p.name.startswith('._')),
 'scope':'Queue process wall includes imports/loading/CPU and compilation; NVML estimate clipped at 3s gaps. Gates rejected within a successful application are counted separately.'}
(OUT/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({'resources':report['resources'],'models':{m:{'dynamic':r['dynamic'],'suffix':r['suffix'],'random':r['random'],'generation':r['generation']} for m,r in report['models'].items()}},indent=2))
