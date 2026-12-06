"""Independent text parser and split audit, preserving original sealed metadata."""
import argparse,hashlib,re
from common import *
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash

def main():
 data='results/phase3e/data-v2';cfg,out=init('results/phase3e/data-audit-v1',[data+'/seal.json','results/phase3e/training-data-v2/seal.json','results/phase3e/lambada-v1/seal.json'],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);docs={};keys={};families={};distance=[];records=[]
 for role in ('calibration','discovery','confirmation'):
  wr=rows(data+f'/wiki-{role}.jsonl');docs[role]={r['document_sha256'] for r in wr};rr=rows(data+f'/recall-{role}.jsonl');keys[role]={k for r in rr for k in r['key_strings']};families[role]={r['family_id'] for r in rr}
  for r in rr:
   assert token_hash(r['tokens'])==r['input_sha256'];text=tok.decode(r['tokens']);before,query=text.rsplit('\n\n',1);facts=dict(re.findall(r'The access color for ([^\n]+?) is (red|blue|green|yellow)[.]',before));key=re.fullmatch(r'The access color for (.+) is',query).group(1);assert len(facts)==4 and key in facts and tok.decode([r['target_token']]).strip()==facts[key]
   nulltext=tok.decode(r['null_tokens']);nb,nq=nulltext.rsplit('\n\n',1);assert nb==before;nk=re.fullmatch(r'The access color for (.+) is',nq).group(1);assert nk not in facts;assert token_hash(r['null_tokens'])==r['null_sha256']
   pos=before.index('The access color for '+key+' is ');actual=len(tok.encode(before[:pos],add_special_tokens=False));dist=len(r['tokens'])-actual;distance.append({'id':r['id'],'recorded_inherited_fact_offset':r['target_fact_offset'],'parsed_fact_offset':actual,'actual_target_to_query_end_tokens':dist,'inserted_distractor_tokens':r['delay_inserted_tokens']})
  records.append({'role':role,'documents':len(wr),'families':len(families[role]),'recall_rows':len(rr),'labels':dict(__import__('collections').Counter(r['target_token'] for r in rr))})
 for a in docs:
  for b in docs:
   if a!=b:assert not docs[a]&docs[b] and not keys[a]&keys[b] and not families[a]&families[b]
 olddocs=set();oldkeys=set()
 for top in ('assets/data','assets/recall_review_v1','results/phase3a','results/phase3b0','results/phase3d'):
  for path in (ROOT/top).rglob('*.jsonl'):
   if path.name.startswith('._') or path.stat().st_size>100_000_000:continue
   for line in path.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not isinstance(r,dict):continue
    if 'document_sha256' in r:olddocs.add(r['document_sha256'])
    if 'key_strings' in r:oldkeys.update(r['key_strings'])
 assert not set.union(*docs.values())&olddocs and not set.union(*keys.values())&oldkeys
 for role in ('train','validation'):
  rr=rows('results/phase3e/training-data-v2/memory-'+role+'.jsonl');kk={k for r in rr for k in r['key_strings']};assert not kk&(oldkeys|set.union(*keys.values()));keys['memory-'+role]=kk
 assert not keys['memory-train']&keys['memory-validation']
 short=rows('results/phase3e/training-data-v2/language-validation.jsonl');assert not {r['document_sha256'] for r in short}&(olddocs|set.union(*docs.values()))
 lambada=rows('results/phase3e/lambada-v1/test.jsonl');assert not {r['document_sha256'] for r in lambada}&olddocs
 write(out/'distances.json',distance);write(out/'summary.json',{'status':'PASS','roles':records,'old_document_fingerprints':len(olddocs),'old_entity_keys':len(oldkeys),'all_cross_role_and_historical_exact_intersections':0,'parsed_fact_offsets_differ_from_inherited_metadata':sum(r['parsed_fact_offset']!=r['recorded_inherited_fact_offset'] for r in distance),'scope':'All facts/answers/absent-key controls independently parsed. Delay axis is INSERTED distractor length, not exact fixed fact-query distance; use distances.json for actual offsets. Exact isolation only, not pretraining/near-duplicate proof.'});seal(out)
if __name__=='__main__':main()
