"""Freeze Full-only validation selection before generating or evaluating Test."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/recall-review.json');p.add_argument('--summaries',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
if out.exists():raise RuntimeError('Selection already frozen; never overwrite')
model_results={};sources={}
for name in a.summaries:
 p=ROOT/name;j=json.loads(p.read_text());assert j['mode']=='validation';model_results[j['model']]=j['results'];sources[name]=hashlib.sha256(p.read_bytes()).hexdigest()
assert set(model_results)==set(cfg['models']);qualified=[];details=[];q=cfg['qualification']
for facts in cfg['candidate_fact_counts']:
 good=[]
 for length in cfg['candidate_context_tokens']:
  key=f'full/facts{facts}/context{length}';checks={}
  for model,rs in model_results.items():
   row=rs[key];checks[model]={'accuracy':row['four_label_accuracy'],'accuracy_ci95':row['accuracy_ci95_family_bootstrap'],'gain_over_null_ci95':row['paired_gain_over_null_ci95'],'visible_value_guess':1/facts,'qualified':row['accuracy_ci95_family_bootstrap'][0]>1/facts+q['min_accuracy_ci_lower_excess_over_visible_value_guess'] and row['paired_gain_over_null_ci95'][0]>q['min_paired_gain_over_unanswerable_query_ci_lower']}
  passed=all(c['qualified'] for c in checks.values());details.append({'facts':facts,'context_tokens':length,'models':checks,'both_models_qualified':passed})
  if passed:good.append(length)
 if good and not qualified:qualified=[facts,good]
result={'status':'QUALIFIED' if qualified else 'NO_CAPABLE_COMMON_CELL','facts':qualified[0] if qualified else None,'context_tokens':qualified[1] if qualified else [],'selection_data':'Validation Full only; no Test predictions read','config_file_sha256':hashlib.sha256((ROOT/a.config).read_bytes()).hexdigest(),'validation_summary_sha256':sources,'details':details}
out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));raise SystemExit(0 if qualified else 1)
