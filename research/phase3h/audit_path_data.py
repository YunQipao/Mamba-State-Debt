"""Independent text/answer parser for new path-memory families."""
import re,itertools
from hcommon import *
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash

def main():
 data='results/phase3h/path-data-v1';cfg,out=init('results/phase3h/path-audit-v1',[data+'/memory.jsonl',data+'/seal.json'],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);rr=rows(data+'/memory.jsonl');groups={};keys=set()
 for r in rr:
  assert token_hash(r['tokens'])==r['input_sha256'];relation={'color':'color','digit':'code','direction':'direction'}[r['task']];pairs=re.findall(r'The registered '+relation+r' for (.+?) is ([^.]+)[.]',tok.decode(r['tokens']));assert len(pairs)==4;key=r['key_strings'][int(r['family_id'].rsplit('/',1)[1])%4];assert tok.encode(' '+dict(pairs)[key],add_special_tokens=False)==[r['target_token']];assert r['key_strings'][4] not in dict(pairs);groups.setdefault((r['family_id'],r['task']),[]).append(r);keys.update(r['key_strings'])
 for g in groups.values():assert len(g)==2 and g[0]['target_token']==g[1]['counterfactual_token'] and g[1]['target_token']==g[0]['counterfactual_token']
 old=set()
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f','g','h')]):
  for p in (ROOT/top).rglob('*.jsonl'):
   if str(p.relative_to(ROOT))==data+'/memory.jsonl' or p.name.startswith('._') or p.stat().st_size>100000000:continue
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if isinstance(r,dict):old.update(r.get('key_strings',[]))
 assert not keys&old;finish(out,{'status':'PASS','rows':len(rr),'families':len({r['family_id'] for r in rr}),'parser_and_swap':'PASS','prior_entity_overlap':0,'scope':'Independent source text parser, exact IDs and old entity exclusion, no pretraining/near-duplicate claim.'})
if __name__=='__main__':main()
