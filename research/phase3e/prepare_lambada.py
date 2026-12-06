import hashlib,json
from common import *
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash
cfg,out=init('results/phase3e/lambada-v1',[],cuda=False);known=set()
for top in ('assets/data','results/phase3a','results/phase3b0','results/phase3d'):
 for p in (ROOT/top).rglob('*.jsonl'):
  if p.stat().st_size>100_000_000:continue
  for line in p.read_text().splitlines():
   try:r=json.loads(line)
   except ValueError:continue
   if isinstance(r,dict) and 'document_sha256' in r:known.add(r['document_sha256'])
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);arrow=next((ROOT/'assets/data').rglob('lambada_openai-test.arrow'));records=[]
for i,r in enumerate(Dataset.from_file(str(arrow))):
 text=r['text'];h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
 if h in known:continue
 context,target=text.rsplit(' ',1);ids=tok.encode(context,add_special_tokens=False);label=tok.encode(' '+target,add_special_tokens=False)
 if len(ids)+len(label)>1024:continue
 known.add(h);records.append({'id':f'phase3e/lambada/{i}','tokens':ids,'target':label,'document_sha256':h,'input_sha256':token_hash(ids)})
 if len(records)==64:break
assert len(records)==64
(out/'test.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records));write(out/'summary.json',{'status':'PASS','rows':64,'source_arrow_sha256':sha(arrow),'test_sha256':sha(out/'test.jsonl'),'scope':'Unused exact documents; standard greedy complete target token span, no original benchmark test filtering by performance.'});seal(out)
