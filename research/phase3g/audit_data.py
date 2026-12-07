"""Independent replay/parser audit of frozen serialized roles and source identities."""
import argparse,re,hashlib,itertools
from common import *
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import articles,token_hash

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2';arrow=next((ROOT/'assets/data/hf').rglob('lambada_openai-test.arrow'));files=[str(p.relative_to(ROOT)) for p in (ROOT/data).glob('*.jsonl')];cfg,out=init(a.output,[*files,data+'/summary.json',str(arrow.relative_to(ROOT)),json.loads((ROOT/'research/phase3g/config.json').read_text())['source']],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);checks=[];docsets={};keysets={};inputsets={};requests={}
 for role in ('calibration','discovery','validation','confirmation','train'):
  rr=rows(data+f'/language-{role}.jsonl');docsets[role]={r['document_sha256'] for r in rr}
  for r in rr:requests[int(r['id'].rsplit('/',1)[1])]=r;assert token_hash(r['tokens'])==r['input_sha256']
 for i,text in enumerate(articles(Dataset.from_parquet(str(ROOT/cfg['source']),cache_dir=str(ROOT/'assets/data/phase3g/hf-cache')))):
  if i in requests:
   r=requests.pop(i);assert hashlib.sha256(' '.join(text.split()).encode()).hexdigest()==r['document_sha256'];assert tok.encode(text,add_special_tokens=False)[:len(r['tokens'])]==r['tokens']
  if not requests:break
 assert not requests
 for role in ('calibration','probe','discovery','confirmation','train'):
  rr=rows(data+f'/memory-{role}.jsonl');keysets[role]={k for r in rr for k in r['key_strings']};inputsets[role]={r['input_sha256'] for r in rr};groups={}
  for r in rr:
   text=tok.decode(r['tokens']);rel={'color':'color','digit':'code','direction':'direction'}[r['task']];facts=dict(re.findall(r'The (?:registered|access) '+rel+r' for (.+?) is ([^.]+)[.]',text));key=r['key_strings'][r['target_index']];assert len(facts)==r['facts'] and tok.encode(' '+facts[key],add_special_tokens=False)==[r['target_token']];assert r['tokens'][r['value_position']]==r['target_token'];assert token_hash(r['tokens'])==r['input_sha256'];groups.setdefault((r['family_id'],r['task'],r['facts'],r['delay']),[]).append(r)
  for group in groups.values():assert len(group)==2 and group[0]['target_token']==group[1]['counterfactual_token'] and group[1]['target_token']==group[0]['counterfactual_token']
  checks.append({'role':role,'families':len({r['family_id'] for r in rr}),'rows':len(rr)})
 for ss in (docsets,keysets,inputsets):assert all(not ss[a]&ss[b] for a,b in itertools.combinations(ss,2))
 source=Dataset.from_file(str(arrow))
 for role in ('probe','confirmation'):
  for r in rows(data+f'/lambada-{role}.jsonl'):
   text=source[int(r['id'].rsplit('/',1)[1])]['text'];prompt,answer=text.rsplit(' ',1);assert tok.encode(prompt,add_special_tokens=False)==r['tokens'];assert tok.encode(' '+answer,add_special_tokens=False)==r['target']
 write(out/'summary.json',{'status':'PASS','roles':checks,'source_parquet_sha256':sha(ROOT/cfg['source']),'source_lambada_arrow_sha256':sha(arrow),'independent_original_document_replay':'PASS','memory_parser_pair_value_position':'PASS','all_role_document_key_input_overlap':0,'scope':'Source/data recheck before confirmation; original data-v2 provenance does not gain retroactively invented fields. Exact checks do not prove near-duplicate/pretraining exclusion.'});seal(out)
if __name__=='__main__':main()
