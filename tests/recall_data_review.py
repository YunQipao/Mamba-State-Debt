"""Independent split, family, balance and scoring/cluster-statistic regression."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from review_provenance import ROOT,capture,write,seal
from recall_statistics import cluster_ci,summarize
from transformers import AutoTokenizer
import re,copy
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/recall-review.json');p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());out=ROOT/a.output
if out.exists():raise RuntimeError('Use a fresh evidence directory')
out.mkdir(parents=True);root=ROOT/cfg['data_root'];sets={};keys={};hashes={};families={}
tokenizer=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
color=r'(red|blue|green|yellow)'
patterns=[r'The access color for ([^\n]+?) is '+color+r'[.]',r'For ([^\n]+?), the assigned color is '+color+r'[.]',r'Record: ([^\n]+?)[.] Access color: '+color+r'[.]',r"([A-Z][A-Za-z]+ [A-Z][A-Za-z]+'s [a-z]+) has the access color "+color+r'[.]']
queries=[r'The access color for (.+) is',r'For (.+), the assigned color is',r'Record: (.+)[.] Access color:']
def parsed_query(q):
 matches=[m.group(1) for pattern in queries if (m:=re.fullmatch(pattern,q))];assert len(matches)==1;return matches[0]
def semantic_oracle(row):
 context,query=tokenizer.decode(row['tokens']).rsplit('\n\n',1);facts={}
 for pattern in patterns:
  for match in re.finditer(pattern,context):
   key,value=match.groups();assert key not in facts;facts[key]=value
 assert len(facts)==row['facts'] and set(facts)==set(row['key_strings'][:-1])
 key=parsed_query(query);assert key==row['key_strings'][row['target_slot']];assert cfg['labels'][row['target_index']]==facts[key]
 null_context,null_query=tokenizer.decode(row['null_tokens']).rsplit('\n\n',1);assert null_context==context and parsed_query(null_query) not in facts
 assert row['label_ids']==[tokenizer.encode(' '+label,add_special_tokens=False)[0] for label in cfg['labels']]

for split in ['calibration','validation','test']:
 p=root/(split+'.jsonl')
 if not p.exists():continue
 rs=[json.loads(x) for x in p.read_text().splitlines()];m=json.loads((root/(split+'-manifest.json')).read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==m['file_sha256'];sets[split]=rs;families[split]={r['family_id'] for r in rs};hashes[split]={r['input_sha256'] for r in rs};assert len(hashes[split])==len(rs);keys[split]=set()
 grouped=collections.defaultdict(list)
 for row in rs:semantic_oracle(row);grouped[row['family_id']].append(row)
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
bad=copy.deepcopy(next(iter(sets.values()))[0]);bad['target_index']=(bad['target_index']+1)%4
try:semantic_oracle(bad)
except AssertionError:pass
else:raise AssertionError('Independent oracle accepted wrong answer metadata')
write(out/'provenance.json',capture({**cfg,'test':'data_metric_regression'},files=[str(p.relative_to(ROOT)) for p in root.glob('*') if p.is_file()]+['configs/recall-review.json'],models=['gpt-neox-20b'],cuda=False));write(out/'summary.json',{'status':'PASS','split_counts':{k:{'families':len(families[k]),'rows':len(v)} for k,v in sets.items()},'exact_token_overlap':0,'entity_key_overlap':0,'family_overlap':0,'paired_variant_difference_positions':2,'label_balance':'exact','independent_text_oracle':'PASS; parse decoded facts/query independently, wrong metadata rejected','metric_fixture':'PASS; 16 independent families, not 32 independent variants','pretraining_overlap':'random synthetic facts; no claim that word/token vocabulary itself is unseen'});seal(out);print('recall data/metric gate PASS')
