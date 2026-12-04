"""Paired document/family analysis; no per-token pseudo-replication."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'results/phase3d'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def interval(values,alpha=.05):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(847225)
 q=np.quantile(a[rng.integers(len(a),size=(20000,len(a)))].mean(1),[alpha/2,1-alpha/2])
 return {'mean':float(a.mean()),'interval':q.tolist(),'alpha':alpha,'units':len(a)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--evaluation',required=True);p.add_argument('--output',required=True);p.add_argument('--performance');a=p.parse_args()
 report={'analysis_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
 'analysis_source_sha256':sha(Path(__file__)),'scope':'130M fixed-budget pilot. Bootstrap unit=document/family; timing repeats describe one GPU session, not independent deployments.',
 'evaluation_seal_sha256':sha(ROOT/a.evaluation/'seal.json'),'quality':{},'training':{},'tasks':{},'resources':{}}
 records=read(ROOT/a.evaluation/'rows.json');names=sorted({r['strategy'] for r in records});by={name:{r['id']:r for r in records if r['strategy']==name} for name in names}
 ids=sorted(by['full']);full=np.array([np.mean(by['full'][i]['nll']) for i in ids]);trained=[n for n in names if (RAW/n/'best.pt').exists()];alpha=.05/6
 for name in names:
  rows=[by[name][i] for i in ids];assert all(x['input_sha256']==by['full'][i]['input_sha256'] for x,i in zip(rows,ids))
  nll=np.array([np.mean(r['nll']) for r in rows]);metrics={'nll':interval(nll),'ppl_exp_mean_document_nll':float(np.exp(nll.mean())),
   'delta_full':interval(nll-full,alpha if name in trained else .05),'kl':interval([np.mean(r['kl']) for r in rows]),'top1':interval([np.mean(r['top1']) for r in rows])}
  if name in trained:
   run=RAW/name;summary=read(run/'summary.json');ck=read(ROOT/a.evaluation/'summary.json')['checkpoint_selection'][name]
   baseline=next(n for n in names if n.startswith('untrained-') and abs(float(n.split('-')[1])-summary['width'])<1e-5) if summary['width']<1 else 'full'
   untrained=np.array([np.mean(by[baseline][i]['nll']) for i in ids]);denom=float((untrained-full).mean())
   metrics['improvement_untrained']=interval(untrained-nll,alpha)
   metrics['gap_recovery_fraction']=float((untrained-nll).mean()/denom) if abs(denom)>1e-12 else None
   report['training'][name]={**summary,'selected_checkpoint':ck,'curve':read(run/'curve.json'),'seal_sha256':sha(run/'seal.json')}
  report['quality'][name]=metrics
 taskpath=ROOT/a.evaluation/'tasks.json'
 if taskpath.exists():
  tasks=read(taskpath)
  for task in sorted({r['task'] for r in tasks}):
   sub=[r for r in tasks if r['task']==task];families=sorted({r['family_id'] for r in sub});report['tasks'][task]={}
   for name in names:
    z=[np.mean([r['correct'] for r in sub if r['family_id']==i and r['strategy']==name]) for i in families]
    fullz=[np.mean([r['correct'] for r in sub if r['family_id']==i and r['strategy']=='full']) for i in families]
    report['tasks'][task][name]={'accuracy':interval(z),'delta_full':interval(np.array(z)-fullz),'variant_count':sum(r['strategy']==name for r in sub)}
    if task=='recall':report['tasks'][task][name]['both_variants_correct_families']=sum(all(r['correct'] for r in sub if r['family_id']==i and r['strategy']==name) for i in families)
 if a.performance:
  report['performance_seal_sha256']=sha(ROOT/a.performance/'seal.json');perf=[]
  for row in read(ROOT/a.performance/'rows.json'):
   for mode,values in row['measurements'].items():
    perf.append({**{k:row[k] for k in ('strategy','engine','batch','weight_bytes','packed_extra_bytes','cache_bytes','cold_prefill_seconds','graph_capture_seconds')},'mode':mode,
     'decode_ms':interval([v['decode']['wall_seconds']*1000/32 for v in values]),
     'request_ms':interval([v['request']['wall_seconds']*1000 for v in values]),
     'peak_allocated_bytes':max(v['peak_allocated_bytes'] for v in values)})
  for row in perf:
   fullrows=[r for r in perf if r['strategy']=='full' and r['batch']==row['batch']]
   full=min(fullrows,key=lambda r:r['request_ms']['mean'])
   row['gain_vs_best_full']=1-row['request_ms']['mean']/full['request_ms']['mean'];row['best_full_engine']=full['engine'];row['best_full_mode']=full['mode']
   raw=read(ROOT/a.performance/'rows.json');z=next(z for z in raw if z['strategy']==row['strategy'] and z['engine']==row['engine'] and z['batch']==row['batch'])
   f=next(z for z in raw if z['strategy']=='full' and z['engine']==full['engine'] and z['batch']==row['batch'])
   xs=np.array([v['request']['wall_seconds'] for v in z['measurements'][row['mode']]]);fs=np.array([v['request']['wall_seconds'] for v in f['measurements'][full['mode']]])
   rng=np.random.default_rng(847226);gains=1-xs[rng.integers(len(xs),size=(20000,len(xs)))].mean(1)/fs[rng.integers(len(fs),size=(20000,len(fs)))].mean(1)
   row['gain_ci95_descriptive_conditional_best_full']=np.quantile(gains,[.025,.975]).tolist()
   if row['strategy']=='full' and row['engine']==full['engine'] and row['mode']==full['mode']:row['gain_ci95_descriptive_conditional_best_full']=[0.,0.]
   row['quality_delta_nll']=report['quality'][row['strategy']]['delta_full']
  report['performance']=perf
  ttft=RAW/'ttft-v1'
  if (ttft/'seal.json').exists():
   report['ttft_seal_sha256']=sha(ttft/'seal.json');report['ttft']=[{k:v for k,v in row.items() if k!='warm_model_only_ttft'}|{'ttft_ms':interval([v['wall_seconds']*1000 for v in row['warm_model_only_ttft']])} for row in read(ttft/'rows.json')]
 mat=read(RAW/'matmamba-130m-v1/rows.json');report['matmamba_discovery']={}
 for history in sorted({r['history'] for r in mat}):
  for policy in ('freeze','zero'):
   rows=[r for r in mat if r['history']==history and r['policy']==policy]
   report['matmamba_discovery'][history+'/'+policy]={key:interval([r[key] for r in rows]) for key in ('gap_delta_nll','w8_delta_nll','w32_delta_nll')}
 if (RAW/'matmamba-recall-v1/seal.json').exists():
  rows=read(RAW/'matmamba-recall-v1/rows.json');families=sorted({r['family_id'] for r in rows});report['matmamba_recall']={}
  for level in (1,2):
   v=[np.mean([r['correct'] for r in rows if r['level']==level and r['family_id']==i]) for i in families]
   f=[np.mean([r['correct'] for r in rows if r['level']==1 and r['family_id']==i]) for i in families]
   report['matmamba_recall'][str(level)]={'accuracy':interval(v),'delta_full':interval(np.array(v)-f),'correct':sum(r['correct'] for r in rows if r['level']==level),'variants':64}
   report['matmamba_recall'][str(level)]['both_variants_correct_families']=sum(all(r['correct'] for r in rows if r['level']==level and r['family_id']==i) for i in families)
 report['isolated_memory']=[read(p) for p in sorted(RAW.glob('memory-*/summary.json')) if (p.parent/'seal.json').exists()]
 report['integrity']={p.parent.name:{'seal_sha256':sha(p),'source_git':read(p.parent/'provenance.json')['git_commit']} for p in RAW.glob('*/seal.json') if (p.parent/'provenance.json').exists()}
 events=[]
 for path in RAW.glob('queue-*/events.jsonl'):events += [json.loads(s) for s in path.read_text().splitlines()]
 telemetry=[json.loads(s) for s in (RAW/'telemetry.jsonl').read_text().splitlines()] if (RAW/'telemetry.jsonl').exists() else []
 telemetry=[s for s in telemetry if s.get('status')=='ok'];covered=active=0.
 for x,y in zip(telemetry,telemetry[1:]):
  dt=min(y['unix_time']-x['unix_time'],3.)
  if x['gpu_process_count']==1:covered+=dt;active+=dt*x['utilization_percent']/100
 report['resources']={'queue_process_wall_seconds':sum(e['seconds'] for e in events if e['event']=='exit'),
  'guard_wait_seconds':sum(e['wait_seconds'] for e in events if e['event']=='start'),'application_failures':sum(e['returncode']!=0 for e in events if e['event']=='exit'),
  'contention_exits':sum(e['contention'] for e in events if e['event']=='exit'),'private_raw_bytes':sum(p.stat().st_size for p in RAW.rglob('*') if p.is_file()),
  'nvml_single_process_sampled_seconds':covered,'nvml_active_equivalent_seconds_estimate':active,
  'sampled_peak_memory_mib':max([s['memory_used_mib'] for s in telemetry],default=None),
  'note':'Process wall includes loading/CPU/cold compilation. NVML utilization integral is approximate; monitor started after early D0 and ended before final fresh-process memory probes, gaps clipped at3s. Queue wall covers those probes. Training summary includes validation.'}
 out=ROOT/a.output;out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(out)
if __name__=='__main__':main()
