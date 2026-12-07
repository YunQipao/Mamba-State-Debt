"""CPU-only frozen paired statistics; original source revisions define proxy labels."""
import argparse,copy,collections,hashlib,json,math,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'results/phase3g';sys.path.insert(0,str(ROOT/'research/phase3e'))
from analysis_core import estimate as _estimate

def estimate(v,**kw):return _estimate(v,seed=1207093,**kw)
def read(p):return json.loads((RAW/p).read_text())
def cluster(rs,key):
 d=collections.defaultdict(list);ids=set()
 for r in rs:
  assert r['id'] not in ids,('duplicate row',r['id']);ids.add(r['id']);d[r.get('family_id',r['id'])].append(float(r[key]))
 return {k:float(np.mean(v)) for k,v in d.items()}
def paired(a,b,key):
 x,y=cluster(a,key),cluster(b,key);assert x.keys()==y.keys() and x,'Unpaired or empty sample';return np.array([x[k]-y[k] for k in sorted(x)])
def sub(rs,name,task,main=False):return [r for r in rs if r['model']==name and r['task']==task and (not main or (r.get('facts')==4 and r.get('delay')==128))]
def static(rs,formal=False):
 result={};alpha=.05/48
 for name in sorted({r['model'] for r in rs}):
  w=sub(rs,name,'wiki');fw=sub(rs,'full','wiki');entry={'memory':{}}
  if w:
   entry.update(nll=estimate([r['nll'] for r in w]),delta_nll_full=estimate(paired(w,fw,'nll'),alpha=alpha,one_sided=True));entry['ppl']=math.exp(entry['nll']['mean'])
  for task in ('color','digit','direction'):
   r=sub(rs,name,task,True);f=sub(rs,'full',task,True)
   if r:entry['memory'][task]={'correct':sum(x['correct'] for x in r),'rows':len(r),'accuracy':estimate(list(cluster(r,'correct').values())),'accuracy_delta_full':estimate(paired(r,f,'correct'),alpha=alpha,one_sided=True),'answer_probability':estimate(list(cluster(r,'answer_probability').values()))}
  other={}
  for task,facts,delay in sorted({(r['task'],r.get('facts',0),r.get('delay',0)) for r in rs if r['model']==name and r['task'] in ('color','digit','direction')}):
   r=[x for x in rs if x['model']==name and (x['task'],x.get('facts'),x.get('delay'))==(task,facts,delay)];other[f'{task}/facts{facts}/delay{delay}']={'correct':sum(x['correct'] for x in r),'rows':len(r)}
  entry['secondary_conditions']=other
  l=sub(rs,name,'lambada')
  if l:entry['lambada']={'correct':sum(r['correct'] for r in l),'rows':len(l)}
  entry['joint_usability_pass']=bool(w) and entry['delta_nll_full']['ci'][1]<=.1 and all(entry['memory'].get(t,{}).get('accuracy_delta_full',{}).get('ci',[-1])[0]>=-.05 for t in ('color','digit','direction'))
  entry['formal_confirmation']=formal;result[name]=entry
 return result

def dynamics(run,formal=False):
 rs=read(run+'/rows.json');gates=read(run+'/gates.json');out={'summary':read(run+'/summary.json'),'gate_count':len(gates),'failed_gates':sum(not r['pass'] for r in gates),'curves':[],'contrasts':[]}
 for case,gap,strategy in sorted({(r['case'],r['gap'],r['strategy']) for r in rs}):
  part=[r for r in rs if (r['case'],r['gap'],r['strategy'])==(case,gap,strategy)]
  for w in ('1','8','32','128'):
   out['curves'].append({'case':case,'gap':gap,'strategy':strategy,'window':int(w),'delta_nll':estimate([r['windows'][w]['delta_nll'] for r in part]),'kl':estimate([r['windows'][w]['kl_full_candidate'] for r in part])})
 def vec(case,strategy,gap=128):return {r['id']:r['windows']['8']['delta_nll'] for r in rs if r['case']==case and r['strategy']==strategy and r['gap']==gap}
 conditions=[('bass96_missing_gap','bass96-all','decay_dormant','bass96-all','local_exact',1),('bass96_trajectory','bass96-all','local_exact',None,None,1),('coordinate96_trajectory','coordinate96-all','local_exact',None,None,1),('bass96_less_than_headjoint18','bass96-all','local_exact','head-joint18','local_exact',-1)]
 requested=64 if formal else 4
 for label,c,s,rc,ss,direction in conditions:
  x=vec(c,s);y=vec(rc,ss) if rc else {k:0 for k in x};keys=sorted(x.keys()&y.keys());missing=requested-len(keys)
  row={'contrast':label,'accepted_documents':len(keys),'requested_documents':requested,'rejected_fraction':missing/requested,'status':'BLOCKED' if missing/requested>.25 else 'ESTIMABLE'}
  if keys:
   e=estimate([x[k]-y[k] for k in keys],alpha=.05/4);row['effect']=e;row['supports_practical_effect']=e['ci'][0]>.02 if direction==1 else e['ci'][1]<-.02
  out['contrasts'].append(row)
 out['boundary_state_errors']=[];sr=read(run+'/state-errors.json')
 for case,gap in sorted({(r['case'],r['gap']) for r in sr}):
  part=[r for r in sr if r['case']==case and r['gap']==gap]
  for layer in range(24):
   for component in ('conv','ssm'):
    metrics={}
    for key in part[0]['layers'][layer][component]:
     v=np.array([r['layers'][layer][component][key] for r in part]);metrics[key]={'mean':float(v.mean()),'sd':float(v.std(ddof=1)) if len(v)>1 else 0.,'min':float(v.min()),'max':float(v.max())}
    out['boundary_state_errors'].append({'case':case,'gap':gap,'layer':layer,'component':component,'documents':len(part),'metrics':metrics,'scope':'Boundary before recovery only, A is zero-lift; local term includes prefix loss. Descriptive state norms, not future quality or formal causal effect.'})
 out['recovery_costs']=read(run+'/recovery-costs.json');return out

def memory_dynamic(run):
 rs=read(run+'/rows.json');g=read(run+'/gates.json');out={'summary':read(run+'/summary.json'),'failed_gates':sum(not x['pass'] for x in g),'cells':[]}
 common={}
 for task in ('color','digit','direction'):
  sets=[]
  for case in sorted({r['case'] for r in rs}):
   for strategy in sorted({r['strategy'] for r in rs}):
    fam=collections.defaultdict(set)
    for r in rs:
     if (r['task'],r['case'],r['strategy'])==(task,case,strategy):fam[r['family_id']].add(r['variant'])
    sets.append({f for f,v in fam.items() if v=={0,1}})
  common[task]=set.intersection(*sets) if sets else set()
 for case,task,strategy in sorted({(r['case'],r['task'],r['strategy']) for r in rs}):
  part=[r for r in rs if (r['case'],r['task'],r['strategy'])==(case,task,strategy)];families=collections.defaultdict(list)
  for r in part:families[r['family_id']].append(r)
  part=[r for f,rr in families.items() if f in common[task] and {r['variant'] for r in rr}=={0,1} and len(rr)==2 for r in rr]
  if not part:continue
  dif=[{**r,'delta_correct':r['correct']-r['full']['correct'],'delta_nll':r['answer_nll']-r['full']['answer_nll'],'delta_contrast':r['logit_contrast']-r['full']['logit_contrast']} for r in part]
  out['cells'].append({'case':case,'task':task,'strategy':strategy,'correct':sum(r['correct'] for r in part),'full_correct':sum(r['full']['correct'] for r in part),'rows':len(part),'complete_families':len(part)//2,'requested_families':128 if out['summary'].get('role')=='confirmation' else 4,'status':'BLOCKED' if len(part)/2 < .75*(128 if out['summary'].get('role')=='confirmation' else 4) else 'CONDITIONAL_ON_NUMERIC_ACCEPTANCE','delta_accuracy':estimate(list(cluster(dif,'delta_correct').values()),alpha=.05/108),'delta_answer_nll':estimate(list(cluster(dif,'delta_nll').values()),alpha=.05/108),'delta_logit_contrast':estimate(list(cluster(dif,'delta_contrast').values()),alpha=.05/108),'scope':'Diagnostic complete paired-family display; conservative108-slot Bonferroni, separate from frozen18 accuracy contrasts. No pooled strategies or post-hoc hypothesis.'})
 out['planned_accuracy_contrasts']=[]
 for task in ('color','digit','direction'):
  for case in sorted({r['case'] for r in rs}):
   local=[r for r in rs if r['task']==task and r['case']==case and r['strategy']=='local_exact' and r['family_id'] in common[task]];zero=[r for r in rs if r['task']==task and r['case']==case and r['strategy']=='zero_natural' and r['family_id'] in common[task]]
   if not local:continue
   full=[{**r,'correct':r['full']['correct']} for r in local]
   for label,x,y in [('local_minus_full',local,full),('zero_minus_local',zero,local)]:
    expected=128 if out['summary'].get('role')=='confirmation' else 4;out['planned_accuracy_contrasts'].append({'task':task,'case':case,'contrast':label,'effect':estimate(paired(x,y,'correct'),alpha=.05/18),'requested_families':expected,'accepted_families':len(common[task]),'status':'BLOCKED' if len(common[task])<.75*expected else 'CONDITIONAL_ON_NUMERIC_ACCEPTANCE','scope':'Original eighteen reserved accuracy contrasts across three tasks; blocked digit slots never recycled.'})
 return out

def public_projection(result):
 public=copy.deepcopy(result)
 for value in public.get('dynamic',{}).values():
  rr=value.pop('recovery_costs',[]);bycase={}
  for case in sorted({r['case'] for r in rr}):
   part=[r for r in rr if r['case']==case];bycase[case]={k:{'median':float(np.median([r[k] for r in part])),'min':min(r[k] for r in part),'max':max(r[k] for r in part),'records':len(part)} for k in part[0] if k.endswith('_seconds')}
  refs={(r['id'],r['gap']):r['full_gap_scan_seconds'] for r in rr};value['recovery_cost_summary']={'per_case':bycase,'unique_full_gap_reference':{'records':len(refs),'median_seconds':float(np.median(list(refs.values()))) if refs else None},'scope':'Diagnostic aggregate times only. Reused Full-gap references deduplicated by document/gap; no deployment latency claim.'}
 if 'causal_controls' in public:
  rr=public['causal_controls'].pop('rows');cells=[]
  for task,site in sorted({(r['task'],r['site']) for r in rr}):
   part=[r for r in rr if r['task']==task and r['site']==site];cells.append({'task':task,'site':site,'families':len(part),'mean_full_donor_contrast_gain':float(np.mean([r['all_layers_ssm_and_conv_oracle']['logit_contrast']-r['corrupt']['logit_contrast'] for r in part])),'scope':'Exploratory accepted-control aggregate, no independent confirmation.'})
  public['causal_controls']['cells']=cells
 for r in public.get('head_axis_control',{}).get('curves',[]):r.pop('per_document_delta_nll',None)
 public['public_export_scope']='Aggregate statistics, structural/gate metadata and source hashes only. Original per-input predictions, logs, tensors and detailed timing records stay in private sealed analysis/raw files.'
 return public

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='analysis-v1');a=p.parse_args();out=RAW/a.output;assert not out.exists();out.mkdir();result={'static_discovery':{},'dynamic':{},'memory_dynamic':{}}
 full=[r for r in read('discovery-v1/rows.json') if r['model']=='full']
 for run in ('discovery-v1','discovery-strong-v1','discovery-highbudget-v1','discovery-weighted-v1'):
  if not (RAW/run/'seal.json').exists():continue
  rs=read(run+'/rows.json');result['static_discovery'][run]={'models':static(rs if any(r['model']=='full' for r in rs) else full+rs),'basis_scope':'Primary delta-weighted' if run=='discovery-weighted-v1' else 'Original-source pre-delta BASS/SPAR proxy; ghost2 is primary author GHOST2; ghost is legacy score','gates':read(run+'/gates.json')}
 if (RAW/'confirmation-static-v1/seal.json').exists():result['static_confirmation']=static(read('confirmation-static-v1/rows.json'),True);result['static_confirmation_gates']=read('confirmation-static-v1/gates.json')
 for run in ('dynamic-weighted-pilot-v1','confirmation-dynamic-v1'):
  if (RAW/run/'seal.json').exists():result['dynamic'][run]=dynamics(run,'confirmation' in run)
 for run in ('memory-dynamic-pilot-v1','confirmation-memory-v1'):
  if (RAW/run/'seal.json').exists():result['memory_dynamic'][run]=memory_dynamic(run)
 if (RAW/'causal-pilot-v1/seal.json').exists():
  rr=read('causal-pilot-v1/rows.json');result['causal']={'summary':read('causal-pilot-v1/summary.json'),'failed_gates':sum(not r['pass'] for r in read('causal-pilot-v1/gates.json')),'cells':[]}
  keys=sorted({(r['task'],r['site'],r['layer'],r['subspace'],r['kind']) for r in rr})
  for task,site,layer,space,kind in keys:
   p=[r for r in rr if (r['task'],r['site'],r['layer'],r['subspace'],r['kind'])==(task,site,layer,space,kind)]
   result['causal']['cells'].append({'task':task,'site':site,'layer':layer,'subspace':space,'kind':kind,'logit_contrast_gain':estimate([r['logit_contrast']-r['baseline']['logit_contrast'] for r in p]),'answer_nll_gain':estimate([r['baseline']['answer_nll']-r['answer_nll'] for r in p]),'scope':'Four exploratory families/task, uncorrected descriptive CI; no universal role inference.'})
 if (RAW/'auxiliary-eval-v1/seal.json').exists():
  quarantined={'aux-gradient-lm-1207094'};ar=[r for r in read('auxiliary-eval-v1/rows.json') if r['model'] not in quarantined];result['auxiliary']={'summary':read('auxiliary-eval-v1/summary.json'),'gates':read('auxiliary-eval-v1/gates.json'),'models':static([r for r in read('confirmation-static-v1/rows.json') if r['model']=='full']+ar),'structure_contrasts':[],'source_quarantined_models':sorted(quarantined),'scope':'Original raw9856 rows retained privately; quarantined seed1 Gradient LM excluded from scientific aggregates. Mixed-objective two-seed comparisons remain strict-source verified.'}
  # Both seeds are separate replicated empirical estimates, never additional document units.
  for seed in (1207094,1207095):
   for objective in ('lm','mixed-total','mixed-language'):
    a=f'aux-joint-{objective}-{seed}';b=f'aux-gradient-{objective}-{seed}';entry={'seed':seed,'objective':objective,'candidate':a,'reference':b}
    for task,key,main in [('wiki','nll',False),('color','correct',True),('digit','correct',True),('direction','correct',True)]:
     x=sub(ar,a,task,main);y=sub(ar,b,task,main)
     if x and y:entry[task]=estimate(paired(x,y,key),alpha=.05/24)
    result['auxiliary']['structure_contrasts'].append(entry)
  result['auxiliary']['rejected_training_review']=read('auxiliary-review-v1/summary.json')
  result['auxiliary']['training']={p.parent.name:json.loads(p.read_text()) for p in RAW.glob('aux-*/summary.json')}
 if (RAW/'causal-joint-v1/seal.json').exists():
  jr=read('causal-joint-v1/rows.json');result['causal_joint']={'summary':read('causal-joint-v1/summary.json'),'gates':read('causal-joint-v1/gates.json'),'cells':[]}
  for task,group,rank,kind in sorted({(r['task'],r['group'],r['rank'],r['kind']) for r in jr},key=str):
   part=[r for r in jr if (r['task'],r['group'],r['rank'],r['kind'])==(task,group,rank,kind)];result['causal_joint']['cells'].append({'task':task,'group':group,'rank':rank,'kind':kind,'contrast_gain':estimate([r['logit_contrast']-r['baseline']['logit_contrast'] for r in part]),'clean_hybrid_contrast_gain':estimate([r['clean_hybrid_reference']['logit_contrast']-r['baseline']['logit_contrast'] for r in part]),'scope':'Post-pilot discovery coverage diagnostic; few accepted families, uncorrected descriptive intervals only, no causal confirmation.'})
 if (RAW/'causal-controls-v1/seal.json').exists():result['causal_controls']={'summary':read('causal-controls-v1/summary.json'),'rows':read('causal-controls-v1/rows.json')}
 events=[json.loads(l) for p in RAW.glob('queue-*/events.jsonl') for l in p.read_text().splitlines()];ex=[r for r in events if r['event']=='exit'];te=[json.loads(s) for s in (RAW/'telemetry.jsonl').read_text().splitlines()];te=[r for r in te if 'utilization_percent' in r];result['resources']={'exclusive_process_wall_seconds':sum(r['seconds'] for r in ex),'completed_processes':len(ex),'nonzero_exits':sum(r['returncode']!=0 for r in ex),'contention_exits':sum(r['contention'] for r in ex),'guard_wait_seconds':sum(r['wait_seconds'] for r in events if r['event']=='start'),'telemetry_samples':len(te),'sampled_peak_mib':max([r['memory_used_mib'] for r in te],default=0),'partial_utilization_integral_seconds':sum((b['unix_time']-a['unix_time'])*a['utilization_percent']/100 for a,b in zip(te,te[1:]) if b['unix_time']-a['unix_time']<5),'raw_bytes':sum(p.stat().st_size for p in RAW.rglob('*') if p.is_file()),'scope':'Process wall includes CPU/compiler. Queue guard waits include mandatory5s idle checks, not all external waiting. Telemetry excludes earliest calibration; no extrapolated total active time.'}
 if (RAW/'head-axis-control-v1/seal.json').exists():
  hp=RAW/'head-axis-control-v1';result['head_axis_control']={'summary':read('head-axis-control-v1/summary.json'),'gates':read('head-axis-control-v1/gates.json'),'curves':[]}
  if (hp/'rows.json').exists():
   hr=read('head-axis-control-v1/rows.json')
   for strategy in sorted({r['strategy'] for r in hr}):
    part=[r for r in hr if r['strategy']==strategy]
    for w in ('1','8','32','128'):result['head_axis_control']['curves'].append({'strategy':strategy,'window':int(w),'documents':len(part),'mean_delta_nll':float(np.mean([r['windows'][w]['delta_nll'] for r in part])),'per_document_delta_nll':[r['windows'][w]['delta_nll'] for r in part],'cache_bytes':part[0]['active_cache_bytes'],'scope':'Post-main-confirmation discovery only; not a fifth formal contrast or independent replication.'})
 result['execution']=[]
 for ep in RAW.glob('execution-*/summary.json'):
  if not (ep.parent/'seal.json').exists():continue
  summary=json.loads(ep.read_text());rr=json.loads((ep.parent/'rows.json').read_text());entry={'run':ep.parent.name,'summary':summary,'modes':{}}
  for mode in ('eager','graph'):
   part=[r for r in rr if r['mode']==mode];entry['modes'][mode]={key:estimate([r[key] for r in part]) for key in ('request_seconds','tpot_seconds','ttft_seconds')};entry['modes'][mode]['peak_allocated_bytes']=max(r['peak_allocated_bytes'] for r in part);entry['modes'][mode]['reserved_bytes']=max(r['reserved_bytes'] for r in part)
  result['execution'].append(entry)
 result['provenance']={'git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_json_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.rglob('*.json') if out not in p.parents},'numpy':np.__version__,'bootstrap_draws':10000,'seed':1207093}
 text=json.dumps(result,indent=2,allow_nan=False)+'\n';(out/'analysis.json').write_text(text);public=public_projection(result);(ROOT/'research/phase3g/analysis.json').write_text(json.dumps(public,indent=2,allow_nan=False)+'\n');(out/'summary.json').write_text(json.dumps({'status':'PASS','scope':'CPU statistics only; raw numerical rejection remains a rejection.'}));files={p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in out.iterdir()};(out/'seal.json').write_text(json.dumps({'files':files},indent=2));print('G paired analysis complete')
if __name__=='__main__':main()
