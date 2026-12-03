"""Quarantine every viewed Full capability sample before any formal run."""
import json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from runtime import ROOT,write_json,digest

def finalize():
 data=ROOT/'assets/data'; mp=ROOT/'results/public/data_manifest.json'; manifest=json.loads(mp.read_text()); source=[json.loads(s) for s in (data/'test.jsonl').read_text().splitlines()]
 if manifest.get('smoke_quarantine_applied'):
  source=[json.loads(s) for s in (data/'smoke_wikitext.jsonl').read_text().splitlines()]+source
 else:write_json(ROOT/'results/public/data_manifest_initial.json',manifest)
 smoke=source[:4];test=source[4:]
 for name,rows in [('smoke_wikitext',smoke),('test',test)]:
  for row in rows:row['split']='capability_smoke' if name.startswith('smoke') else 'test'
  (data/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
 manifest['splits']['capability_smoke']=[{k:v for k,v in r.items() if k!='tokens'} for r in smoke];manifest['splits']['test']=[{k:v for k,v in r.items() if k!='tokens'} for r in test];manifest['smoke_quarantine_applied']=True;manifest['revision_reason']='Full capability smoke initially viewed first4 test articles; all4 permanently excluded from formal test before any baseline matrix. No quality-based selection.';write_json(mp,manifest)
 revisions=json.loads((ROOT/'configs/data_revisions.json').read_text());tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);raw=load_dataset('EleutherAI/lambada_openai',split='test',revision=revisions['lambada'],cache_dir=str(data/'hf'));rows=[]
 for i,row in enumerate(raw):
  text=row['text'];context,target=text.rsplit(' ',1);ids=tok.encode(context,add_special_tokens=False);label=tok.encode(' '+target,add_special_tokens=False)
  if len(ids)+len(label)>1024:continue
  rows.append({'id':f'lambada:test:{i}','context':ids,'target':label,'token_sha256':digest(json.dumps([ids,label],separators=(',',':')).encode()),'document_sha256':digest(' '.join(text.split()).encode())})
  if len(rows)==144:break
 for name,subset in [('smoke_lambada',rows[:16]),('lambada',rows[16:144])]:
  (data/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in subset))
 write_json(ROOT/'results/public/lambada_manifest.json',{'dataset':'EleutherAI/lambada_openai','revision':revisions['lambada'],'split':'test','selection':'First144 examples <=1024 tokens, first16 capability only and excluded; next128 formal test. No quality-based filtering.','capability_samples':[{k:v for k,v in r.items() if k not in ['context','target']} for r in rows[:16]],'samples':[{k:v for k,v in r.items() if k not in ['context','target']} for r in rows[16:144]]})
 assert not {r['document_sha256'] for r in rows[:16]}&{r['document_sha256'] for r in rows[16:144]}
 print('Final split:',len(test),'WikiText test,',len(smoke),'WikiText smoke,128 LAMBADA test,16 LAMBADA smoke',flush=True)
if __name__=='__main__':finalize()
