"""Independent split, family, balance and scoring/cluster-statistic regression."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from review_provenance import ROOT,capture,write,seal
from recall_review import cluster_ci,summarize
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/recall-review.json');p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
if out.exists():raise RuntimeError('Use a fresh evidence directory')
out.mkdir(parents=True);root=ROOT/cfg['data_root'];sets={};keys={};hashes={};families={}
for split in ['calibration','validation','test']:
 p=root/(split+'.jsonl')
 if not p.exists():continue
 rs=[json.loads(x) for x in p.read_text().splitlines()];m=json.loads((root/(split+'-manifest.json')).read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==m['file_sha256'];sets[split]=rs;families[split]={r['family_id'] for r in rs};hashes[split]={r['input_sha256'] for r in rs};assert len(hashes[split])==len(rs);keys[split]=set()
 grouped=collections.defaultdict(list)
 for row in rs:grouped[row['family_id']].append(row)
 assert len(grouped)*2==len(rs)
 for family,rows in grouped.items():
  assert {r['variant'] for r in rows}=={0,1};r,s=sorted(rows,key=lambda r:r['variant']);assert r['target_index']!=s['target_index'];assert r['key_strings']==s['key_strings'];assert len(r['tokens'])==len(s['tokens']);assert sum(x!=y for x,y in zip(r['tokens'],s['tokens']))==2;keys[split].update(r['key_strings']);assert r['input_sha256']!=r['null_sha256'];assert r['key_strings'][-1] not in r['key_strings'][:-1]
 for cell in {(r['facts'],r['context_tokens']) for r in rs}:
  counts=collections.Counter(r['target_index'] for r in rs if (r['facts'],r['context_tokens'])==cell);assert max(counts.values())==min(counts.values()),counts
for a1 in sets:
 for b in sets:
  if a1<b:assert not keys[a1]&keys[b] and not hashes[a1]&hashes[b] and not families[a1]&families[b]
# Perfect synthetic predictor must score 1; null 1/4; swapped labels 0.
fixture=[]
for family in range(16):
 for variant in [0,1]:
  target=(family+variant)%4;fixture.append({'id':f'{family}/{variant}','family_id':str(family),'variant':variant,'facts':4,'context_tokens':128,'strategy':'full','correct':1,'null_correct':int(target==0),'unrestricted_correct':1,'answer_nll':0.0,'last_value_correct':int(target==0),'wrong_label_correct':0,'prediction_index':target})
j=next(iter(summarize(fixture,cfg).values()));assert j['families']==16 and j['rows']==32 and j['four_label_accuracy']==1 and j['unanswerable_query_accuracy']==.25 and j['wrong_label_control_accuracy']==0 and j['accuracy_ci95_family_bootstrap']==[1,1];assert cluster_ci([0]*16)==[0,0]
write(out/'provenance.json',capture({**cfg,'test':'data_metric_regression'},files=[str(p.relative_to(ROOT)) for p in root.glob('*') if p.is_file()]+['configs/recall-review.json']));write(out/'summary.json',{'status':'PASS','split_counts':{k:{'families':len(families[k]),'rows':len(v)} for k,v in sets.items()},'exact_token_overlap':0,'entity_key_overlap':0,'family_overlap':0,'paired_variant_difference_positions':2,'label_balance':'exact','metric_fixture':'PASS; 16 independent families, not 32 independent variants','pretraining_overlap':'random synthetic facts; no claim that word/token vocabulary itself is unseen'});seal(out);print('recall data/metric gate PASS')
