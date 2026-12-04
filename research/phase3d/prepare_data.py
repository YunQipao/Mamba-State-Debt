"""New document-level disjoint cohorts from existing public cached WikiText."""
import json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import articles,token_hash
from review_provenance import capture,write,seal,sha

cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());out=ROOT/cfg['data'];out.mkdir(parents=True,exist_ok=False)
old=list((ROOT/'assets/data').glob('*.jsonl'))
old+=list((ROOT/'results/phase3a').glob('data-*/wiki-*.jsonl'))
old+=list((ROOT/'results/phase3b0').glob('data-*/wiki-*.jsonl'))
old=[p for p in old if not p.name.startswith('._')]
write(out/'provenance.json',capture(cfg,['research/phase3d/config.json','research/phase3d/TRAINING_PROTOCOL.md',
 'research/phase3d/prepare_data.py',cfg['wiki_train_arrow'],*[str(p.relative_to(ROOT)) for p in old]],models=['gpt-neox-20b','gpt2'],cuda=False))
known=set();prefixes=set()
for p in old:
 for line in p.read_text().splitlines():
  r=json.loads(line)
  if 'document_sha256' in r:known.add(r['document_sha256'])
  if 'tokens' in r:prefixes.add(token_hash(r['tokens'][:257]))
import hashlib
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
gpt=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt2',local_files_only=True)
candidates=[]
for i,text in enumerate(articles(Dataset.from_file(str(ROOT/cfg['wiki_train_arrow'])))):
 h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
 if h in known:continue
 ids=tok.encode(text,add_special_tokens=False)
 if len(ids)<513 or token_hash(ids[:257]) in prefixes:continue
 known.add(h);prefixes.add(token_hash(ids[:257]));candidates.append({'id':f'phase3d/wiki/{i}',
 'document_sha256':h,'tokens':ids,'gpt2_tokens':gpt.encode(text,add_special_tokens=False),'input_sha256':token_hash(ids)})
random.Random(cfg['seed']).shuffle(candidates)
offset=0;cohorts={}
for role,count in [('calibration',cfg['calibration_documents']),('discovery',cfg['discovery_documents']),
 ('validation',cfg['validation_documents']),('test',cfg['test_documents'])]:
 cohorts[role]=[{**r,'tokens':r['tokens'][:1025],'gpt2_tokens':r['gpt2_tokens'][:1025],
 'input_sha256':token_hash(r['tokens'][:1025])} for r in candidates[offset:offset+count]];offset+=count
 assert len(cohorts[role])==count
train=[]
for r in candidates[offset:]:
 for start in range(0,min(len(r['tokens'])-cfg['length'],8192),cfg['length']):
  ids=r['tokens'][start:start+cfg['length']+1]
  if len(ids)==cfg['length']+1:train.append({'id':r['id']+f'/chunk{start}',
    'document_sha256':r['document_sha256'],'tokens':ids,'input_sha256':token_hash(ids)})
random.Random(cfg['seed']).shuffle(train);assert len(train)>=cfg['batch']*cfg['steps'],len(train)
cohorts['train']=train
manifest={};used_docs={};used_tokens={}
for role,rows in cohorts.items():
 path=out/(role+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
 used_docs[role]={r['document_sha256'] for r in rows};used_tokens[role]={token_hash(r['tokens'][:257]) for r in rows}
 manifest[role]={'rows':len(rows),'documents':len(used_docs[role]),'sha256':sha(path),'tokens':sum(len(r['tokens'])-1 for r in rows)}
for role in used_docs:
 for other in used_docs:
  if role!=other:assert not used_docs[role]&used_docs[other] and not used_tokens[role]&used_tokens[other]
write(out/'summary.json',{'status':'PASS','manifest':manifest,'old_files':[str(p.relative_to(ROOT)) for p in old],
 'source':'Cached official WikiText2 train; unused articles only. Exact article/window exclusions, not pretraining or near-duplicate guarantee.'})
seal(out);print(json.dumps(manifest,indent=2))
