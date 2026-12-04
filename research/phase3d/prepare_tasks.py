"""Freeze new recall families and unused LAMBADA examples, CPU only."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import make_recall,rows,token_hash
from review_provenance import capture,write,seal,sha

cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());out=ROOT/'results/phase3d/tasks-v1';out.mkdir(parents=True,exist_ok=False)
old=list((ROOT/'assets/recall_review_v1').glob('*.jsonl'))
old+=list((ROOT/'results/phase3a').glob('data-*/recall-*.jsonl'))+list((ROOT/'results/phase3b0').glob('data-*/recall-*.jsonl'))
old=[p for p in old if not p.name.startswith('._')]
arrow=next((ROOT/'assets/data/hf/EleutherAI___lambada_openai').rglob('lambada_openai-test.arrow'))
rcfg={'recall_seed':847220,'recall_prefix':512,'recall_gap':128,'recall_terminal_context':128,'discovery_families':8,'confirmation_families':32}
write(out/'provenance.json',capture({**cfg,'recall':rcfg,'lambada_examples':32},['research/phase3d/config.json',
 'research/phase3d/TRAINING_PROTOCOL.md','research/phase3d/prepare_tasks.py',str(arrow.relative_to(ROOT)),
 'assets/data/lambada.jsonl',*[str(p.relative_to(ROOT)) for p in old]],models=['gpt-neox-20b'],cuda=False))
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
recall=make_recall(rcfg,tok,[r for p in old for r in rows(p)])
for r in recall:
 for k in ('id','family_id'):r[k]=r[k].replace('phase3a/','phase3d/')
for name,part in [('recall-discovery',recall[:16]),('recall-test',recall[16:])]:
 (out/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in part))
known={r['document_sha256'] for r in rows(ROOT/'assets/data/lambada.jsonl')};lam=[]
for i,r in enumerate(Dataset.from_file(str(arrow))):
 text=r['text'];h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
 if h in known:continue
 context,target=text.rsplit(' ',1);ids=tok.encode(context,add_special_tokens=False);label=tok.encode(' '+target,add_special_tokens=False)
 if len(ids)+len(label)>1024:continue
 known.add(h);lam.append({'id':f'phase3d/lambada/{i}','tokens':ids,'target':label,'document_sha256':h,'input_sha256':token_hash(ids)})
 if len(lam)==32:break
assert len(lam)==32
(out/'lambada-test.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in lam))
write(out/'summary.json',{'status':'PASS','recall_discovery_families':8,'recall_test_families':32,'lambada_test_examples':32,
 'files':{p.name:sha(p) for p in out.glob('*.jsonl')},'scope':'New unused exact entity keys and unused LAMBADA rows. Basic names/templates overlap; not new pretrained-knowledge claim.'});seal(out)
