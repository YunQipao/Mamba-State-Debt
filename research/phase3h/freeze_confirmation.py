"""Freeze only from discovery/control seals; never reads confirmation predictions."""
import json,hashlib,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 dest=ROOT/'research/phase3h/CONFIRMATION_LOCK.json';assert not dest.exists();base=ROOT/'results/phase3h';required=['data-v2','data-audit-v1','validation-v1','dynamic-pilot-v1','failure-ledger-v1','validation-workspace-v1','static-pilot-v4','history-pilot-v1'];seals={}
 for n in required:
  p=base/n/'seal.json';assert p.exists(),n+' incomplete';seals[str(p.relative_to(ROOT))]=sha(p)
 vg=json.loads((base/'validation-workspace-v1/gates.json').read_text());names={g['test'] for g in vg if g['pass']};assert {'identity_native_full','gradient_compact_vs_masked','joint_compact_vs_masked','gradient_same_local_input','joint_same_local_input','selectednorm_vs_ordinary_head','bass-112_compact_padding_scan_step','sparr-112_compact_padding_scan_step','sparfull-112_compact_padding_scan_step','wrong_state_index','omitted_conv_history'}<=names
 dg=json.loads((base/'dynamic-pilot-v1/gates.json').read_text());assert sum(g['kind']=='native_full_noop' and g['pass'] for g in dg)>=3 and all(g['pass'] for g in dg if g['kind']=='same_local_input')
 sr=json.loads((base/'static-pilot-v3/rows.json').read_text());ability={}
 for task in ('color','digit','direction'):
  a=[r['correct'] for r in sr if r['candidate']=='full' and r['task']==task];b=[r['correct'] for r in sr if r['candidate']=='full-null' and r['task']==task];ability[task]={'full':statistics.mean(a),'null':statistics.mean(b),'rows':len(a),'pass':statistics.mean(a)>=.4 and statistics.mean(a)-statistics.mean(b)>=.1}
 hg=json.loads((base/'history-pilot-v1/gates.json').read_text());hr=json.loads((base/'history-pilot-v1/rows.json').read_text());history={};allowed=[]
 for task in ('color','digit','direction'):
  history[task]={}
  for place in ('prefix','gap','both'):
   fams={r['family_id'] for r in hr if r['task']==task and r['placement']==place};complete=0
   for f in fams:
    have={(r['variant'],r['query'],r['strategy']) for r in hr if r['family_id']==f and r['task']==task and r['placement']==place};need={(v,q,s) for v in (0,1) for q in ('during','after') for s in ('zero_natural','decay_dormant','local_exact','full_gap_recompute')};complete+=need<=have
   gates=[g for g in hg if g['task']==task and g.get('placement')==place and g['kind']=='native_scan_noop'];rejected=sum(not g['pass'] for g in gates);history[task][place]={'requested_families':4,'complete_families':complete,'native_rejected_rows':rejected,'native_rows':len(gates),'pass':complete>=3 and ability[task]['pass']}
   if history[task][place]['pass']:allowed.append([task,place])
 lock={'phase':'3H','frozen_before_confirmation':True,'data':'results/phase3h/data-v2','source_seal_sha256':seals,'seed':1207108,'primary_rank':96,'prefix':128,'gap':128,'post':128,'dynamic_cases':{'mamba2-130m':['head-joint','stateonly-joint','head-gradient','stateonly-gradient','bass96','coordinate96','full-noD','joint-selectedD','joint-selectednorm'],'mamba2-370m':['head-gradient','stateonly-gradient','bass96','coordinate96','full-noD']},'documents':{'mamba2-130m':80,'mamba2-370m':40},'static_candidates':['full','ghost2-112','bass-112','sparr-112','sparfull-112'],'static_families_per_task':512,'static_full_competence':ability,'history_families':64,'history_pilot_cells':history,'history_confirmed_cells':allowed,'history_primary_slots':18,'blocked_history_slots_not_reclaimed':True,'statistics':{'bootstrap_draws':10000,'dynamic130_two_sided_alpha':.05/4,'dynamic370_two_sided_alpha':.05/3,'scope':'Separate predeclared model-specific families; no pooled7-comparison FWER claim','static_one_sided_alpha':.05/16,'history_two_sided_alpha':.05/18,'delta_nll_upper':.1,'memory_difference_lower':-.05,'minimum_history_effect':.02,'maximum_numeric_family_rejection':.25},'static_candidate_selection':'Existing G rankings, bases and protected layers fixed. No new H score selection. Performance priority protected-Full112 then SPAR-R112 then BASS112.','pilot_scalar_effects_used_for_selection':False,'original_partial_static_rows_sha256':sha(base/'static-pilot-v3/rows.json'),'scope':'Natural independent confirmation n80 proceeds after4/4 pilot Native and36/36 local gates. Static all four candidates are evaluated even if discovery weak; inability-marked task cannot certify usability. History cells failing pilot are not run, slots remain blocked. Native whole-scan no-op original tolerance remains required per evaluated cell. New370M only after its own calibration and relevant Native/local gates and budget.'}
 dest.write_text(json.dumps(lock,indent=2)+'\n');print(json.dumps({'ability':ability,'history_confirmed_cells':allowed},indent=2))
if __name__=='__main__':main()
