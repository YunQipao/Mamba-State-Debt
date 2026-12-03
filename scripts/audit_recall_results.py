"""Independent raw-prediction/cohort/score auditor; no model or evaluator import."""
import argparse,collections,hashlib,json,math
from pathlib import Path
from review_audit_metadata import execution_metadata
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args();data=ROOT/'assets/recall_review_v1';test=[json.loads(s) for s in (data/'test.jsonl').read_text().splitlines()];expected={r['id']:r for r in test};selection=json.loads((data/'selection.json').read_text());cfg=json.loads((ROOT/'configs/recall-review.json').read_text());report={'status':'PASS','runs':[],'errors':[],'audit_execution':execution_metadata(__file__,numpy_version=np.__version__,numpy_entry_sha256=hashlib.sha256(Path(np.__file__).read_bytes()).hexdigest())}
def ci(x,seed=20261203):
 x=np.array(x,float);rng=np.random.default_rng(seed);return np.quantile([x[rng.choice(len(x),len(x),replace=True)].mean() for _ in range(2000)],[.025,.975]).tolist()
for name in a.runs:
 try:
  directory=ROOT/name;rs=[json.loads(s) for s in (directory/'raw.jsonl').read_text().splitlines()];summary=json.loads((directory/'summary.json').read_text());strategies=['full','static_prefix','random-0','random-1','random-2','gradient','anchor'];assert summary['strategies']==strategies;keys=[(r['strategy'],r['id']) for r in rs];assert len(keys)==len(set(keys))==len(expected)*len(strategies);base={r['id']:r for r in rs if r['strategy']=='full'};overall={}
  for strategy in strategies:
   rows=[r for r in rs if r['strategy']==strategy];assert {r['id'] for r in rows}==set(expected);families=collections.defaultdict(list)
   for r in rows:
    source=expected[r['id']];assert r['input_sha256']==source['input_sha256'] and r['null_sha256']==source['null_sha256'];assert r['target_index']==source['target_index'];assert all(r[k]==source[k] for k in ['family_id','variant','target_slot','template']);assert r['candidate_label_ids']==source['label_ids'];assert r['context_tokens']==source['context_tokens'];assert r['facts']==source['facts'];logits=np.array(r['four_label_logits']);lp=logits-(np.max(logits)+np.log(np.exp(logits-np.max(logits)).sum()));assert int(np.argmax(logits))==r['prediction_index'];assert np.allclose(lp,r['four_label_logprobs'],atol=1e-12,rtol=0);assert r['correct']==int(r['prediction_index']==source['target_index']);assert r['wrong_label_correct']==int(r['prediction_index']==(source['target_index']+1)%4);assert r['last_value_correct']==int(source['last_value_index']==source['target_index']);assert r['input_tokens']==len(source['tokens']);assert r['target_token_id']==source['label_ids'][source['target_index']];assert abs(r['target_logit']-logits[source['target_index']])<1e-11;assert r['global_logsumexp']>=float(np.max(logits));assert r['unrestricted_correct']==int(r['unrestricted_prediction_token_id']==r['target_token_id']);assert abs((r['global_logsumexp']-r['target_logit'])-r['answer_nll'])<1e-11;assert all(math.isfinite(float(v)) for v in [r['answer_nll'],*logits,*lp]);assert r['head_budget']==(576 if '130' in summary['model'] else 1536)-(0 if strategy=='full' else (48 if '130' in summary['model'] else 96));families[r['family_id']].append(r)
    if strategy!='full':
     ref=np.array(base[r['id']]['four_label_logprobs']);kl=float(np.sum(np.exp(ref)*(ref-lp)));assert abs(kl-r['kl_four_label'])<1e-11
   assert len(families)==1024 and all(len(v)==2 for v in families.values());means=[np.mean([r['correct'] for r in v]) for v in families.values()];overall[strategy]={'families':len(families),'accuracy':float(np.mean(means)),'unrestricted_accuracy':float(np.mean([r['unrestricted_correct'] for r in rows])),'pair_both_correct':float(np.mean([all(r['correct'] for r in v) for v in families.values()])),'delta_nll_answer_mean':float(np.mean([r['answer_nll']-base[r['id']]['answer_nll'] for r in rows]))}
   for length in selection['context_tokens']:
    cell=[r for r in rows if r['context_tokens']==length];group=collections.defaultdict(list)
    for r in cell:group[r['family_id']].append(r)
    av=[np.mean([r['correct'] for r in v]) for v in group.values()];delta=[np.mean([r['correct']-base[r['id']]['correct'] for r in v]) for v in group.values()];item=summary['results'][f'{strategy}/facts{selection["facts"]}/context{length}'];assert abs(np.mean(av)-item['four_label_accuracy'])<1e-12;assert np.allclose(ci(av),item['accuracy_ci95_family_bootstrap'],atol=1e-12,rtol=0);assert np.allclose(ci(delta),item['paired_delta_accuracy_ci95'],atol=1e-12,rtol=0)
    calculated={'families':len(group),'rows':len(cell),'unrestricted_next_token_accuracy':np.mean([r['unrestricted_correct'] for r in cell]),'pair_both_correct':np.mean([all(r['correct'] for r in v) for v in group.values()]),'answer_nll_full_vocabulary':np.mean([r['answer_nll'] for r in cell]),'kl_four_label_full_to_candidate':np.mean([r.get('kl_four_label',0) for r in cell]),'top1_four_label_agreement':np.mean([r['prediction_index']==base[r['id']]['prediction_index'] for r in cell]),'last_value_heuristic_accuracy':np.mean([r['last_value_correct'] for r in cell]),'wrong_label_control_accuracy':np.mean([r['wrong_label_correct'] for r in cell]),'visible_value_guess':1/selection['facts'],'uniform_four_label_chance':.25,'continuation_nll_window':1}
    for metric,value in calculated.items():assert abs(value-item[metric])<1e-11,metric
    if strategy=='full':
     assert all(r['null_correct'] in [0,1] for r in cell);nv=[np.mean([r['null_correct'] for r in v]) for v in group.values()];gain=[v-n for v,n in zip(av,nv)];assert abs(np.mean(nv)-item['unanswerable_query_accuracy'])<1e-12;assert np.allclose(ci(gain),item['paired_gain_over_null_ci95'],atol=1e-12,rtol=0)
   # Secondary aggregate: resample within each context length, retaining equal length weights.
   groups=[]
   for length in selection['context_tokens']:
    groups.append([np.mean([r['correct'] for r in v]) for v in families.values() if v[0]['context_tokens']==length])
   rng=np.random.default_rng(20261203);boots=[np.mean([np.mean(np.array(g)[rng.integers(0,len(g),len(g))]) for g in groups]) for _ in range(2000)];overall[strategy]['secondary_overall_stratified_ci95']=np.quantile(boots,[.025,.975]).tolist()
  # Re-evaluate capability on independent Test without selecting or filtering any cells.
  qualification=[]
  for length in selection['context_tokens']:
   item=summary['results'][f'full/facts{selection["facts"]}/context{length}'];ok=item['accuracy_ci95_family_bootstrap'][0]>1/selection['facts']+.05 and item['paired_gain_over_null_ci95'][0]>.05;qualification.append(ok)
  report['runs'].append({'model':summary['model'],'status':'PASS','raw_rows':len(rs),'independent_families_per_strategy':1024,'persisted_primary_scores_recomputed':True,'null_control_scope':'Boolean inference scores preserved; aggregation and family CIs recomputed. Null prediction vectors were not retained; same source-verified evaluator as primary.','all_pairings_and_head_budgets_verified':True,'test_full_capability_pass':all(qualification),'overall_secondary':overall})
 except Exception as exc:report['status']='FAIL';report['errors'].append({'run':name,'error':repr(exc)})
out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'models':[r['model'] for r in report['runs']],'errors':report['errors']}));raise SystemExit(0 if report['status']=='PASS' else 1)
