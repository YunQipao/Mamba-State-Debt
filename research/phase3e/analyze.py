"""Independent CPU paired analysis. No model invocation, threshold tuning or data selection."""
import collections,hashlib,json,math,platform,statistics,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from review_provenance import sha,write,capture,seal
from analysis_core import estimate,paired,spearman,clustered,indexed
RAW=ROOT/'results/phase3e'
def read(p):return json.loads((RAW/p).read_text())
def quality(records):
 names=sorted({r['strategy'] for r in records});full=[r for r in records if r['strategy']=='full'];result={};qalpha=.05/(max(20,len(names)-1)*2)
 for name in names:
  rs=[r for r in records if r['strategy']==name];w=[r for r in rs if r['task']=='wiki'];wf=[r for r in full if r['task']=='wiki'];entry={}
  if w:
   values=[r['nll'] for r in indexed(w).values()];entry['nll']=estimate(values);entry['ppl']=math.exp(float(np.mean(values)));entry['delta_nll_full']=estimate(paired(w,wf,'nll'),alpha=qalpha,one_sided=True);entry['language_usable']=entry['delta_nll_full']['ci'][1]<=.1
  entry['recall']={}
  for delay in (32,128,512):
   rr=[r for r in rs if r['task']=='recall' and r['delay']==delay];rf=[r for r in full if r['task']=='recall' and r['delay']==delay]
   if not rr:continue
   units=clustered(rr,'correct');prob=clustered(rr,'answer_probability');entry['recall'][str(delay)]={'accuracy':estimate(list(units.values())),'correct':int(sum(r['correct'] for r in rr)),'rows':len(rr),'answer_probability':estimate(list(prob.values())),'accuracy_delta_full':estimate(paired(rr,rf,'correct',True),alpha=qalpha,one_sided=True),'answer_nll_delta_full':estimate(paired(rr,rf,'answer_nll',True))}
   entry['recall'][str(delay)]['usable']=entry['recall'][str(delay)]['accuracy_delta_full']['ci'][0]>=-.05
  lam=[r for r in rs if r['task']=='lambada']
  if lam:entry['lambada']={'correct':sum(r['correct'] for r in lam),'rows':len(lam),'accuracy':estimate([r['correct'] for r in lam])}
  entry['usable_128']=entry.get('language_usable',False) and entry['recall'].get('128',{}).get('usable',False);result[name]=entry
 return result

def contrasts(records,pairs,alpha):
 result=[]
 for a,b in pairs:
  ar=[r for r in records if r['strategy']==a];br=[r for r in records if r['strategy']==b]
  if not ar or not br:continue
  w=[r for r in ar if r['task']=='wiki'];wf=[r for r in br if r['task']=='wiki'];a8=[r for r in ar if r['task']=='recall' and r['delay']==128];b8=[r for r in br if r['task']=='recall' and r['delay']==128]
  delta=estimate(paired(a8,b8,'correct',True),alpha=alpha);lang=estimate(paired(w,wf,'nll'),alpha=alpha);result.append({'candidate':a,'reference':b,'accuracy_delta':delta,'nll_delta':lang,'query_nll_delta':estimate(paired(a8,b8,'answer_nll',True)),'structure_gain_pass':delta['mean']>=.05 and delta['ci'][0]>0 and lang['ci'][1]<=.1})
 return result

def importance():
 r=read('importance-v1/rows.json');language=np.asarray([x['deletion_derivative'] for x in r if x['task']=='wiki']);groups={}
 for x in r:
  if x['task']=='recall':groups.setdefault(x['family_id'],[]).append(x['deletion_derivative'])
 memory=np.asarray([np.mean(v,0) for k,v in sorted(groups.items())]);a,b=language.mean(0),memory.mean(0);rng=np.random.default_rng(930617);boot=[]
 for _ in range(10000):boot.append(spearman(language[rng.integers(0,len(language),len(language))].mean(0),memory[rng.integers(0,len(memory),len(memory))].mean(0)))
 result={'language_documents':len(language),'memory_families':len(memory),'signed_gate_global_spearman':spearman(a,b),'signed_gate_global_spearman_ci95_by_document_family':np.quantile(boot,[.025,.975]).tolist(),'within_layer_spearman':[spearman(x,y) for x,y in zip(a,b)],'top4_overlap_per_layer':[len(set(np.argsort(x)[-4:])&set(np.argsort(y)[-4:]))/4 for x,y in zip(a,b)],'scope':'Same readout-gate deletion estimator; exploratory score separation does not establish causal rank reversal.'}
 for d in (32,128,512):
  v=np.asarray([x['deletion_derivative'] for x in r if x['task']=='recall' and x['delay']==d]).mean(0);result['language_vs_memory_delay'+str(d)]=spearman(a,v)
 result['split_half_memory_spearman']=spearman(memory[:8].mean(0),memory[8:].mean(0))
 source=read('importance-v1/scores.json');base=read('importance-v1/mappings.json')['gradient']['orders'];gxw=np.asarray([[24-o.index(h) for h in range(24)] for o in base]);decay=-np.exp(np.asarray(source['A_log']))*np.logaddexp(0,np.asarray(source['dt_bias']));ghost=read('ghost-calibration-v1/scores.json');norm=np.asarray(ghost['state_energy']).sum(-1);forward=np.asarray(ghost['head_scores']);energy=np.asarray(source['energy'])
 result['memory_score_correlations']={n:spearman(b,v) for n,v in [('original_gxw_rank',gxw),('nominal_log_decay_A_softplus_bias',decay),('state_energy',norm),('ghost_head_diagonal_product',forward),('postnorm_readout_energy',energy)]};return result

def ablations():
 disc=read('ablations-discovery-v1/rows.json');confirm=read('ablations-confirmation-v1/rows.json');result={'reversal_confirmation':[],'layer_effects':[]};idx=indexed(disc,key=('intervention','id','task'))
 for layer in (0,12):
  names=[f'layer{layer}-memory_high_language_low',f'layer{layer}-language_high_memory_low'];part=[[r for r in confirm if r['intervention']==n] for n in names];w=[[r for r in p if r['task']=='wiki'] for p in part];q=[[r for r in p if r['task']=='recall' and r['delay']==128] for p in part];l=estimate(paired(w[0],w[1],'nll'),alpha=.05/4);m=estimate(paired(q[0],q[1],'answer_nll',True),alpha=.05/4);result['reversal_confirmation'].append({'layer':layer,'language_M_minus_L':l,'memory_M_minus_L':m,'pass':l['ci'][1]<-.01 and m['ci'][0]>.02})
 for layer in range(24):
  name=f'layer{layer}-gradient-bottom4';rr=[r for r in disc if r['intervention']==name];w=[r['nll']-r['full']['nll'] for r in rr if r['task']=='wiki'];q=[{**r,'effect':r['answer_nll']-r['full']['answer_nll']} for r in rr if r['task']=='recall' and r['delay']==128];t=[r for r in rr if r['task']=='trajectory_shadow'];result['layer_effects'].append({'layer':layer,'language_delta':estimate(w),'memory_answer_nll_delta':estimate(list(clustered(q,'effect').values())),'trajectory_gap_delta':estimate([r['gap_delta_nll'] for r in t]),'trajectory_w8_delta':estimate([r['delta_nll'] for r in t])})
 pairs=read('interactions-v1/rows.json');result['interactions']=[]
 for pair in ((0,12),(4,18),(8,23)):
  rs=[r for r in pairs if r['layers']==list(pair)]
  for task,metric,delay in [('wiki','nll',None),('recall','answer_nll',128)]:
   effects=[]
   for r in rs:
    if r['task']!=task or r.get('delay')!=delay:continue
    one,two=[idx[(f'layer{i}-gradient-bottom4',r['id'],r['task'])] for i in pair];v=r[metric]-one[metric]-two[metric]+one['full'][metric];effects.append({**r,'effect':v})
   values=list(clustered(effects,'effect').values());result['interactions'].append({'layers':pair,'task':task,'union_minus_sum_effect':estimate(values)})
 return result

def performance():
 result=[]
 for path in sorted(RAW.glob('perf-*')):
  if not (path/'seal.json').exists():continue
  s=json.loads((path/'summary.json').read_text());rs=json.loads((path/'rows.json').read_text())
  for mode in ('eager','graph'):
   v=[r for r in rs if r['mode']==mode];tp=json.loads((path/f'tpot-{mode}.json').read_text());result.append({'run':path.name,'engine':s['engine'],'heads':s['heads'],'batch':s['batch'],'mode':mode,'request_ms':estimate([r['request_seconds']*1000 for r in v]),'cuda_stream_ms':estimate([r['cuda_stream_seconds']*1000 for r in v]),'tpot_ms':estimate(np.asarray(tp)*1000),'tokens_per_second':s['batch']/statistics.mean(tp),'peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in v),'weight_and_buffer_unique_storage_bytes':s['storage']['all_unique_storage_bytes'],'weight_unique_storage_bytes':s['storage']['parameter_unique_storage_bytes'],'cache_bytes':s['cache_bytes'],'warm_ttft_ms':estimate(np.asarray(s['warm_ttft_seconds'])*1000),'cold_prefill_seconds':s['cold_prefill_seconds'],'prefill_scope':s['prefill_scope'],'capture_seconds':s['capture_seconds']})
 for r in result:
  full=[x for x in result if x['batch']==r['batch'] and x['heads']==24];best=min(full,key=lambda x:x['request_ms']['mean']);r['best_full_reference']=best['run']+'/'+best['mode'];r['gain_vs_best_full']=1-r['request_ms']['mean']/best['request_ms']['mean']
 return result

def resources():
 events=[json.loads(line) for p in RAW.glob('queue-*/events.jsonl') for line in p.read_text().splitlines()];exits=[r for r in events if r['event']=='exit'];tele=[json.loads(s) for s in (RAW/'telemetry-late.jsonl').read_text().splitlines()];ok=[x for x in tele if x.get('status')=='ok'];integral=sum((b['unix_time']-a['unix_time'])*a['utilization_percent']/100 for a,b in zip(ok,ok[1:]) if b['unix_time']-a['unix_time']<5)
 return {'queue_exits':len(exits),'nonzero_exits':sum(x['returncode']!=0 for x in exits),'contention_exits':sum(x['contention'] for x in exits),'exclusive_process_wall_seconds_including_compile_cpu':sum(x['seconds'] for x in exits),'guard_wait_seconds':sum(x['wait_seconds'] for x in events if x['event']=='start'),'late_telemetry_samples':len(ok),'late_telemetry_start_unix':ok[0]['unix_time'] if ok else None,'late_telemetry_end_unix':ok[-1]['unix_time'] if ok else None,'late_covered_utilization_integral_seconds':integral,'late_sampled_peak_gpu_mib':max((x['memory_used_mib'] for x in ok),default=None),'control_restart_idle_gap_seconds':json.loads((RAW/'resumed-driver.json').read_text())['start_unix']-next(r['unix_time'] for r in exits if r['output']=='results/phase3e/confirmation-v1'),'scope':'Queue wall is conservative GPU reservation/execution bound including compilation/CPU, not measured active kernel time. NVML began during later training; early utilization and peak not reconstructed. CPU prepare failures are separate.'}

def main():
 out=RAW/'analysis-v2';out.mkdir(parents=True,exist_ok=False);files=[str(p.relative_to(ROOT)) for p in (Path(__file__).parent).glob('*.py')]+['research/phase3e/CONFIRMATION_PROTOCOL.md','research/phase3e/TRAINING_PROTOCOL.md']
 for p in RAW.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.jsonl') and out not in p.parents and 'data-v' not in p.parent.name and p.name not in ('provenance.json',):files.append(str(p.relative_to(ROOT)))
 write(out/'provenance.json',capture({'seed':930617,'bootstrap':10000,'command':sys.argv,'numpy_version':np.__version__},files,cuda=False))
 raw=read('confirmation-v1/rows.json');result={'confirmation':quality(raw),'untrained_contrasts':contrasts(raw,[('memory_anchor','gradient_anchor'),('memory','gradient'),('joint','gradient'),('joint','language_gate')],.05/4),'training_contrasts':contrasts(raw,[('train-B-joint-lm','train-A-gradient-lm'),('train-C-gradient-memory','train-A-gradient-lm'),('train-D-joint-memory','train-C-gradient-memory')],.05/3),'importance':importance(),'ablations':ablations(),'performance':performance(),'resources':resources()}
 mat=read('matmamba-confirmation-v1/rows.json');result['matmamba']={}
 for level in (1,2):
  for d in (32,128,512):
   rr=[r for r in mat if r['level']==level and r['delay']==d];result['matmamba'][f'{level}-delay{d}']={'accuracy':estimate(list(clustered(rr,'correct').values())),'correct':sum(r['correct'] for r in rr),'rows':len(rr)}
 result['matmamba_half_minus_full']={str(d):estimate(paired([r for r in mat if r['level']==2 and r['delay']==d],[r for r in mat if r['level']==1 and r['delay']==d],'correct',True)) for d in (32,128,512)};result['training']={p.name:json.loads((p/'summary.json').read_text()) for p in RAW.glob('train-*') if (p/'seal.json').exists()};result['bf16']=[{'batch':r['batch'],'fraction':r['fraction'],'pass':r['pass'],'first_failed_logits_step':next((x['step'] for x in r['checks'] if not x['logits']['pass']),None)} for name in ('bf16-v1','bf16-b16-v2') for r in read(name+'/rows.json')];result['gradient_depth']=[{'depth':r['depth'],'variant':r['variant'],'passed':sum(x['pass'] for x in r['gradient']),'count':len(r['gradient']),'max_relative_l2':max(x['relative_l2'] for x in r['gradient'])} for r in read('gradient-depth-v1/rows.json')]
 matched=read('matched-input-v1/rows.json');ml=np.asarray([r['lm_gate_deletion'] for r in matched]).mean(0);mq=np.asarray([r['query_gate_deletion'] for r in matched]).mean(0);mh=np.asarray([r['query_history_deletion'] for r in matched]).mean(0);ms=np.asarray([r['query_suffix_deletion'] for r in matched]).mean(0);result['matched_input']={'same_input_lm_query_spearman':spearman(ml,mq),'history_l1_fraction_by_layer':(np.abs(mh).sum(1)/(np.abs(mh).sum(1)+np.abs(ms).sum(1)+1e-12)).tolist(),'decomposition_max_abs':float(np.max(np.abs(mq-mh-ms))),'unused_answer_input_max_gradient':max(r['unused_answer_input_max_gradient'] for r in matched),'scope':'Calibration only; time-resolved readout sensitivity, not SSM-write importance.'}
 erasure=read('state-erasure-v1/rows.json');base={r['id']:r for r in erasure if r['intervention']=='full'};result['state_erasure']=[]
 for name in sorted({r['intervention'] for r in erasure}-{'full'}):
  for component in ('ssm','conv','both'):
   for task,metric in [('wiki','nll'),('recall','answer_nll')]:
    part=[{**r,'effect':r[metric]-base[r['id']][metric]} for r in erasure if r['intervention']==name and r['state_component']==component and r['task']==task];result['state_erasure'].append({'intervention':name,'component':component,'task':task,'effect':estimate(list(clustered(part,'effect').values()))})
 result['shared_storage']={str(k):read(f'shared-gate-v1/storage-{k}.json') for k in (24,20,12)};result['shared_dynamic']=read('shared-dynamic-v1/rows.json');result['profile']=read('profile-views-v1/summary.json');result['schedule']={}
 schedule=read('schedule-discovery-v1/rows.json')
 for name in ('gradient','gradient_legacy_anchor','joint'):
  rs=[r for r in schedule if r['strategy']==name];result['schedule'][name]={str(w):{k:estimate([r['windows'][str(w)][k] for r in rs]) for k in ('A_minus_F','L_minus_F','A_minus_L')} for w in (1,8,32,128)}
 write(out/'analysis.json',result);write(ROOT/'research/phase3e/analysis.json',result);write(out/'summary.json',{'status':'PASS','scope':'CPU statistics and accounting, not experimental gate acceptance. All confidence units are documents/families; latency intervals are within-session repeats only.'});seal(out);print('CPU analysis complete')
if __name__=='__main__':main()
