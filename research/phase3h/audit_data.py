"""Independent exact split/parser and inherited sealed-input audit, CPU only."""
import re,itertools,hashlib
from hcommon import *
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash,articles
from datasets import Dataset

def main():
 data=CFG['data'];files=[str(p.relative_to(ROOT)) for p in (ROOT/data).glob('*.jsonl')];cfg,out=init('results/phase3h/data-audit-v1',files+[data+'/seal.json'],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);old_docs=set();old_prefix=set();old_keys=set()
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f','g')]):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100000000:continue
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not isinstance(r,dict):continue
    if r.get('document_sha256'):old_docs.add(r['document_sha256'])
    if isinstance(r.get('tokens'),list):old_prefix.add(token_hash(r['tokens'][:257]))
    old_keys.update(r.get('key_strings',[]))
 roles={};requests={};keys={};counts={}
 for p in (ROOT/data).glob('*.jsonl'):
  rr=rows(str(p.relative_to(ROOT)));counts[p.name]=len(rr)
  for r in rr:assert token_hash(r['tokens'])==r['input_sha256']
  if p.name.startswith('language'):
   roles[p.name]={r['document_sha256'] for r in rr};assert not roles[p.name]&old_docs
   for r in rr:assert token_hash(r['tokens'][:257]) not in old_prefix;requests[int(r['id'].rsplit('/',1)[1])]=r
  else:
   keys[p.name]={k for r in rr for k in r['key_strings']};assert not keys[p.name]&old_keys
   groups={}
   for r in rr:
    rel={'color':'color','digit':'code','direction':'direction'}[r['task']];text=tok.decode(r['tokens']);facts=re.findall(r'The registered '+rel+r' for (.+?) is ([^.]+)[.]',text);factmap=dict(facts);k=r['key_strings'][int(r['family_id'].rsplit('/',1)[1])%4];assert tok.encode(' '+factmap[k],add_special_tokens=False)==[r['target_token']];assert len(facts)==(8 if r['placement']=='both' else 4);assert r['key_strings'][8] not in factmap;groups.setdefault((r['family_id'],r['task'],r['placement']),[]).append(r)
   for rr2 in groups.values():assert len(rr2)==2 and rr2[0]['target_token']==rr2[1]['counterfactual_token'] and rr2[1]['target_token']==rr2[0]['counterfactual_token']
 for ss in (roles,keys):assert all(not ss[a]&ss[b] for a,b in itertools.combinations(ss,2))
 for i,text in enumerate(articles(Dataset.from_parquet(str(ROOT/'assets/data/phase3f/wiki103-train0.parquet'),cache_dir=str(ROOT/'assets/data/phase3h/hf-cache')))):
  if i in requests:
   r=requests.pop(i);assert hashlib.sha256(' '.join(text.split()).encode()).hexdigest()==r['document_sha256'];assert tok.encode(text,add_special_tokens=False)[:len(r['tokens'])]==r['tokens']
  if not requests:break
 assert not requests
 inherited={}
 for directory,files2 in [('results/phase3g/calibration-v1',['bases.pt']),('results/phase3g/ghost2-calibration-v1',['mappings.json']),('results/phase3g/spar-weighted112-v1',['summary.json']),('results/phase3e/mappings-v2',['mappings.json'])]:
  seal2=json.loads((ROOT/directory/'seal.json').read_text())['files']
  for name in files2:assert sha(ROOT/directory/name)==seal2[name]['sha256'];inherited[directory+'/'+name]=seal2[name]['sha256']
 finish(out,{'status':'PASS','counts':counts,'exact_old_and_role_overlap':0,'source_document_token_replay':'PASS','independent_parser_and_label_swap':'PASS','inherited_sealed_input_sha256':inherited,'scope':'No near-duplicate or pretraining guarantee. Invalid initial data-v1 excluded; H source provenance remains original committed worktree.'})
if __name__=='__main__':main()
