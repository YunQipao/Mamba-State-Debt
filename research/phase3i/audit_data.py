"""Independent source text/labels/roles and exclusion audit; CPU only."""
import re,itertools
from icommon import *
from transformers import AutoTokenizer
from datasets import Dataset
from prepare_phase3a_data import articles,token_hash

def main():
 data=CFG['data'];extra=[str(p.relative_to(ROOT)) for p in (ROOT/data).glob('*.jsonl')];cfg,out=init('results/phase3i/data-audit-v1',extra+[data+'/seal.json'],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);old_docs=set();old_keys=set();old_tokens=set();docroles={};keyroles={};requests={};counts={}
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f','g','h')]):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100000000:continue
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if isinstance(r,dict):
     if 'document_sha256' in r:old_docs.add(r['document_sha256'])
     old_keys.update(r.get('key_strings',[]))
     if isinstance(r.get('tokens'),list):old_tokens.add(token_hash(r['tokens'][:257]))
 for p in (ROOT/data).glob('*.jsonl'):
  rr=rows(str(p.relative_to(ROOT)));counts[p.name]=len(rr)
  for r in rr:assert token_hash(r['tokens'])==r['input_sha256']
  if p.name.startswith('language'):
   docroles[p.name]={r['document_sha256'] for r in rr};assert not docroles[p.name]&old_docs
   for r in rr:assert token_hash(r['tokens'][:257]) not in old_tokens;requests[int(r['id'].rsplit('/',1)[1])]=r
  else:
   keyroles[p.name]={k for r in rr for k in r['key_strings']};assert not keyroles[p.name]&old_keys;groups={}
   for r in rr:
    text=tok.decode(r['tokens']);pattern=r'The parcel marked (.+?) was shipped to ([^.]+)[.]' if r['task']=='shipping' else r'The registered '+('color' if r['task']=='color' else 'code')+r' for (.+?) is ([^.]+)[.]';facts=re.findall(pattern,text);assert len(facts)==r['facts'];key=r['key_strings'][int(r['family_id'].rsplit('/',1)[1])%r['facts']];assert tok.encode(' '+dict(facts)[key],add_special_tokens=False)==[r['target_token']];assert r['key_strings'][8] not in dict(facts);assert token_hash(r['null_tokens'])==r['null_sha256'];groups.setdefault((r['family_id'],r['task'],r['placement']),[]).append(r)
   for g in groups.values():assert len(g)==2 and g[0]['target_token']==g[1]['counterfactual_token'] and g[1]['target_token']==g[0]['counterfactual_token']
 for roles in (docroles,keyroles):assert all(not roles[a]&roles[b] for a,b in itertools.combinations(roles,2))
 for i,text in enumerate(articles(Dataset.from_parquet(str(ROOT/'assets/data/phase3f/wiki103-train0.parquet'),cache_dir=str(ROOT/'assets/data/phase3i/hf-cache')))):
  if i in requests:
   r=requests.pop(i);assert hashlib.sha256(' '.join(text.split()).encode()).hexdigest()==r['document_sha256'];assert tok.encode(text,add_special_tokens=False)[:len(r['tokens'])]==r['tokens']
  if not requests:break
 assert not requests;finish(out,{'status':'PASS','counts':counts,'exact_old_and_role_overlap':0,'independent_parser_label_swap_and_source_token_replay':'PASS','scope':'Exact identity only; no pretraining/near-duplicate guarantee. No new model output.'})
if __name__=='__main__':main()
