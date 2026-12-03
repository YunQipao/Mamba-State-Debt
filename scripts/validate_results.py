"""Independent completeness, finite-metric, pairing and input-integrity audit."""
import argparse,json,math
from pathlib import Path
from runtime import ROOT,write_json
p=argparse.ArgumentParser();p.add_argument('--output',default='results/private/formal-validation.json');a=p.parse_args();report={'status':'PASS','models':{},'errors':[]}
expected={}
for task,file,key in [('wikitext','data_manifest.json','test'),('lambada','lambada_manifest.json',None)]:
 m=json.loads((ROOT/'results/public'/file).read_text());rs=m['splits'][key] if key else m['samples'];expected[task]={r['id']:r['token_sha256'] for r in rs}
plans=[('full',None),('static_prefix',None),('random',0),('random',1),('random',2),('gradient',None),('anchor',None)]
def finite(obj):
 if isinstance(obj,float):return math.isfinite(obj)
 if isinstance(obj,dict):return all(finite(v) for v in obj.values())
 if isinstance(obj,list):return all(finite(v) for v in obj)
 return True
for name in ['130','370']:
 try:
  directory=ROOT/'results/private'/f'benchmark-{name}-final';raw=[json.loads(x) for x in (directory/'raw.jsonl').read_text().splitlines()];summary=json.loads((directory/'summary.json').read_text());assert summary['errors']==0;assert all(r['status']=='ok' and finite(r) for r in raw);keys=[(r['task'],r['id'],r['strategy'],r['mask_seed']) for r in raw];assert len(keys)==len(set(keys));assert len(raw)==sum(map(len,expected.values()))*len(plans)
  for strategy,seed in plans:
   for task,ids in expected.items():
    rows=[r for r in raw if (r['task'],r['strategy'],r['mask_seed'])==(task,strategy,seed)];assert {r['id'] for r in rows}==set(ids);assert all(r['input_sha256']==ids[r['id']] for r in rows)
    if task=='wikitext':
     assert all(abs(math.log(r['ppl'])-r['nll'])<1e-8 for r in rows);nll=sum(r['nll_sum'] for r in rows)/sum(r['tokens'] for r in rows);assert abs(summary['results'][f'{task}/{strategy}/{seed}']['nll']-nll)<1e-10
   timing=json.loads((directory/f'timing-{strategy}-{seed}.json').read_text());assert finite(timing);assert len(timing['raw_seconds'])==30;assert timing['prefill_tokens']==128 and timing['decode_tokens']==32;assert timing['cache_bytes']>0;assert all(x[0]>0 and x[1]>0 for x in timing['raw_seconds'])
  cal=json.loads((directory/'calibration.json').read_text());allowed={r['id'] for r in json.loads((ROOT/'results/public/data_manifest.json').read_text())['splits']['calibration']};assert set(cal['document_ids'])==allowed;arch=json.loads((directory/'architecture.json').read_text());assert len(cal['orders'])==len(arch['mixers']);assert all(set(order)==set(range(m['nheads'])) for order,m in zip(cal['orders'],arch['mixers']))
  report['models'][name]={'status':'PASS','raw_rows':len(raw),'unique_pairs':len(keys),'task_counts':{k:len(v) for k,v in expected.items()},'strategies':len(plans),'timing_repetitions_per_strategy':30,'all_inputs_match_frozen_manifests':True,'all_quality_metrics_finite':True,'calibration_ids_train_only':True}
 except Exception as exc:report['status']='FAIL';report['errors'].append({'model':name,'error':repr(exc)})
# MatMamba has a different tokenizer, so audit within its own checkpoint track.
from transformers import AutoTokenizer
from benchmark import load_rows
from runtime import digest
neox=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
gpt2=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt2',local_files_only=True)
mat_expected={r['id']:digest(json.dumps(gpt2.encode(neox.decode(r['tokens']),add_special_tokens=False),separators=(',',':')).encode()) for r in load_rows('test')}
for name in ['130','370']:
 try:
  directory=ROOT/'results/private'/f'matmamba-{name}-final';raw=[json.loads(x) for x in (directory/'raw.jsonl').read_text().splitlines()];summary=json.loads((directory/'summary.json').read_text());assert all(g['status']=='pass' for g in summary['gates']) and {g['tier'] for g in summary['gates']}=={1,2,4,8};assert all(finite(r) for r in raw)
  keys=[(r['task'],r['id'],r['tier']) for r in raw];assert len(keys)==len(set(keys))==740
  for tier in [1,2,4,8]:
   for task,ids in expected.items():
    rs=[r for r in raw if r['task']==task and r['tier']==tier];assert {r['id'] for r in rs}==set(ids)
    if task=='wikitext':assert all(r['input_sha256']==mat_expected[r['id']] for r in rs)
   j=json.loads((directory/f'tier-{tier}.json').read_text());assert len(j['timing']['raw_seconds'])==30;rs=[r for r in raw if r['task']=='wikitext' and r['tier']==tier];assert abs(j['nll']-sum(r['nll_sum'] for r in rs)/sum(r['tokens'] for r in rs))<1e-10;assert abs(math.log(j['ppl'])-j['nll'])<1e-10
  report['models']['MatMamba-'+name]={'status':'PASS','raw_rows':740,'tiers':4,'all_gates_passed':True,'same_source_cohort':True,'wiki_retokenized_input_hashes_match':True,'lambada_token_identity':'source ID plus frozen NeoX/GPT2 revisions and conversion source hash; no per-row target hash in original Mat run'}
 except Exception as exc:report['status']='FAIL';report['errors'].append({'model':'MatMamba-'+name,'error':repr(exc)})
write_json(ROOT/a.output,report);print(json.dumps(report));raise SystemExit(0 if report['status']=='PASS' else 1)
