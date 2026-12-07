"""Independent serialized-input parser and exact overlap audit, CPU only."""
import argparse,re,hashlib,itertools
from common import *
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1';files=[str(p.relative_to(ROOT)) for p in (ROOT/data).glob('*.jsonl')];cfg,out=init(a.output,files+[data+'/summary.json'],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);roles=('train','validation','calibration','discovery','confirmation');docs={};keys={};inputs={};checks=[];dist=[]
 for role in roles:
  docs[role]={r['document_sha256'] for r in rows(data+f'/language-{role}.jsonl')};keys[role]=set();inputs[role]=set()
  for r in rows(data+f'/language-{role}.jsonl'):assert token_hash(r['tokens'])==r['input_sha256'];inputs[role].add(r['input_sha256'])
  memory=rows(data+f'/memory-{role}.jsonl')
  for r in memory:
   assert token_hash(r['tokens'])==r['input_sha256'];keys[role].update(r['key_strings']);inputs[role].add(r['input_sha256']);text=tok.decode(r['tokens']);rel='color' if r['task']=='color' else 'code';labels=['red','blue','green','yellow'] if r['task']=='color' else ['1','2','3','4'];template=r['template'];facts=re.findall(r'The (?:access|recorded) '+rel+r' for (.+?) is (red|blue|green|yellow|[1-4])[.]',text);assert len(facts)==4
   targetidx=(r['target_index']+1)%4 if r.get('query_number')==2 else r['target_index'];key=r['key_strings'][targetidx];value=dict(facts)[key];assert tok.encode(' '+value,add_special_tokens=False)==[r['target_token']]
   assert all(k in r['key_strings'][:4] for k,v in facts);assert r['key_strings'][4] not in dict(facts)
   if role in ('train','validation'):assert len(r['tokens'])==257 and r['tokens'][-1]==r['target_token']
   if not r.get('query_number'):
    assert r['tokens'][r['query_start']:len(r['tokens'])-(1 if role in ('train','validation') else 0)]==r['query_tokens'];assert r['query_start']-r['facts_end']==r['delay_inserted_tokens']
   dist.append({'id':r['id'],'facts_end':r['facts_end'],'query_start_first':r['query_start'],'inserted_tokens':r['delay_inserted_tokens'],'query_number':r.get('query_number',1)})
  grouped={}
  for r in memory:
   if r.get('query_number')==2:continue
   grouped.setdefault((r['family_id'],r['task'],r['delay_inserted_tokens']),[]).append(r)
  for k,rr in grouped.items():assert len(rr)==2 and rr[0]['target_token']!=rr[1]['target_token'] and len(rr[0]['tokens'])==len(rr[1]['tokens'])
  checks.append({'role':role,'language_documents':len(docs[role]),'memory_families':len({r['family_id'] for r in memory}),'rows':len(memory)})
 for a,b in itertools.combinations(roles,2):assert not docs[a]&docs[b] and not keys[a]&keys[b] and not inputs[a]&inputs[b]
 old=rows_manifest=json.loads((ROOT/data/'summary.json').read_text())['old_manifests'];old_docs=set();old_keys=set()
 for file,h in old.items():
  assert sha(ROOT/file)==h
  for line in (ROOT/file).read_text().splitlines():
   try:r=json.loads(line)
   except ValueError:continue
   if isinstance(r,dict):
    if 'document_sha256' in r:old_docs.add(r['document_sha256'])
    old_keys.update(r.get('key_strings',[]))
 assert not set.union(*docs.values())&old_docs and not set.union(*keys.values())&old_keys
 write(out/'distances.json',dist);write(out/'summary.json',{'status':'PASS','roles':checks,'historical_doc_overlap':0,'historical_entity_overlap':0,'role_document_entity_input_overlap':0,'independent_fact_target_null_pair_parser':'PASS','metadata_caveat':'corrupt_target is unused placeholder (next-index fact), not guaranteed paired corrupt answer; causal.py correctly reads actual paired row target. Never use it as truth. query2 first-query metadata retained and explicitly secondary.','source_sha256':sha(ROOT/cfg['source']),'scope':'Exact normalized article/key/input overlap. Not near duplicate/pretraining/template lexicon independence. No model prediction.'});seal(out)
if __name__=='__main__':main()
