"""Fixed document samples. Source splits, exact text and token hashes audited."""
import hashlib,json,argparse
from pathlib import Path
from huggingface_hub import HfApi
from datasets import load_dataset
from transformers import AutoTokenizer
from runtime import ROOT,write_json,provenance,digest
p=argparse.ArgumentParser(); p.add_argument('--length',type=int,default=257); p.add_argument('--test-docs',type=int,default=64); args=p.parse_args()
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
revisions=json.loads((ROOT/'configs/data_revisions.json').read_text()); rev=revisions['wikitext']
seen_text=set(); seen_tokens=set(); manifest={'dataset':'Salesforce/wikitext','revision':rev,'configuration':'wikitext-2-raw-v1','tokenizer':'EleutherAI/gpt-neox-20b','length':args.length,'splits':{},'excluded_duplicates':{},'near_duplicate_check':'not performed; exact normalized document and token window checks only'}
for split,role,count in [('train','calibration',8),('validation','validation',16),('test','test',args.test_docs)]:
    data=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split=split,revision=rev,cache_dir=str(ROOT/'assets/data/hf'))
    # Group at article headings to keep windows from one article in one role.
    docs=[]; current=[]
    for row in data:
        s=row['text']
        if s.strip().startswith('= ') and s.strip().endswith(' =') and not s.strip().startswith('= ='):
            if current: docs.append(''.join(current))
            current=[s]
        else: current.append(s)
    if current: docs.append(''.join(current))
    selected=[]; duplicates=0
    for doc_id,text in enumerate(docs):
        norm=' '.join(text.split()); h=digest(norm.encode()); ids=tok.encode(text,add_special_tokens=False)
        if len(ids)<args.length: continue
        ids=ids[:args.length]; th=digest(json.dumps(ids,separators=(',',':')).encode())
        if h in seen_text or th in seen_tokens: duplicates+=1; continue
        seen_text.add(h); seen_tokens.add(th)
        selected.append({'id':f'{split}:article:{doc_id}','document_sha256':h,'token_sha256':th,'tokens':ids,'split':role})
        if len(selected)==count: break
    path=ROOT/'assets/data'/f'{role}.jsonl'; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in selected))
    manifest['splits'][role]=[{k:v for k,v in r.items() if k!='tokens'} for r in selected]; manifest['excluded_duplicates'][role]=duplicates
    print(role,len(selected),flush=True)
write_json(ROOT/'results/public/data_manifest.json',manifest)
# Official LAMBADA OpenAI test: no training, calibration, or task tuning.
rev2=revisions['lambada']
raw=load_dataset('EleutherAI/lambada_openai',split='test',revision=rev2,cache_dir=str(ROOT/'assets/data/hf'))
rows=[]
for i,row in enumerate(raw):
    text=row['text']; context,target=text.rsplit(' ',1)
    ids=tok.encode(context,add_special_tokens=False); label=tok.encode(' '+target,add_special_tokens=False)
    if len(ids)+len(label)>1024: continue
    rows.append({'id':f'lambada:test:{i}','context':ids,'target':label,'document_sha256':digest(' '.join(text.split()).encode())})
    if len(rows)==128: break
(ROOT/'assets/data/lambada.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
write_json(ROOT/'results/public/lambada_manifest.json',{'dataset':'EleutherAI/lambada_openai','revision':rev2,'split':'test','selection':'first 128 examples <=1024 tokens; exploratory subset, not official full result','samples':[{k:v for k,v in r.items() if k not in ['context','target']} for r in rows]})

from finalize_splits import finalize
finalize()
