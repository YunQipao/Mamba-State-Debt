"""Fresh article/entity cohorts. Never consult a model or a confirmation prediction."""
import hashlib,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import articles,token_hash,make_recall
from review_provenance import capture,write,seal,sha
cfg=json.loads((ROOT/'research/phase3e/config.json').read_text());out=ROOT/cfg['data'];out.mkdir(parents=True,exist_ok=False)
paths=[]
for top in ('assets/data','assets/recall_review_v1','results/phase3a','results/phase3b0','results/phase3d'):
 for p in (ROOT/top).rglob('*.jsonl'):
  if not p.name.startswith('._') and p.stat().st_size<100_000_000:paths.append(p)
known=set();prefixes=set();oldrec=[]
for p in paths:
 for line in p.read_text().splitlines():
  try:r=json.loads(line)
  except ValueError:continue
  if not isinstance(r,dict):continue
  if 'document_sha256' in r:known.add(r['document_sha256'])
  if 'tokens' in r and isinstance(r['tokens'],list):prefixes.add(token_hash(r['tokens'][:257]))
  if 'key_strings' in r:oldrec.append(r)
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True)
candidates=[];arrows=list((ROOT/'assets/data/hf/Salesforce___wikitext').rglob('*validation.arrow'))+list((ROOT/'assets/data/hf/Salesforce___wikitext').rglob('*test.arrow'))
for arrow in arrows:
 for i,text in enumerate(articles(Dataset.from_file(str(arrow)))):
  h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest();ids=tok.encode(text,add_special_tokens=False)
  if h in known or len(ids)<513 or token_hash(ids[:257]) in prefixes:continue
  known.add(h);prefixes.add(token_hash(ids[:257]));ids=ids[:513]
  candidates.append({'id':f'phase3e/{arrow.name}/{i}','task':'wiki','document_sha256':h,'tokens':ids,'input_sha256':token_hash(ids)})
random.Random(cfg['seed']).shuffle(candidates)
need=sum(cfg[k+'_documents'] for k in ('calibration','discovery','confirmation'))
write(out/'inventory.json',{'available_new_documents':len(candidates),'requested':need,'old_jsonl_files':len(paths),'old_recall_rows':len(oldrec)})
assert len(candidates)>=need,(len(candidates),need)
write(out/'provenance.json',capture(cfg,['research/phase3e/config.json','research/phase3e/PROTOCOL.md',str(Path(__file__).relative_to(ROOT)),*[str(p.relative_to(ROOT)) for p in paths],*[str(p.relative_to(ROOT)) for p in arrows]],models=['gpt-neox-20b'],cuda=False))
offset=0
for role in ('calibration','discovery','confirmation'):
 n=cfg[role+'_documents'];part=candidates[offset:offset+n];offset+=n
 (out/f'wiki-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in part))
# Reuse audited generator only for unseen entity banks/family swaps. Then move all facts before controlled delay.
rcfg={'recall_seed':cfg['seed']+1,'recall_prefix':512,'recall_gap':128,'recall_terminal_context':128,'discovery_families':cfg['calibration_families']+cfg['discovery_families'],'confirmation_families':cfg['confirmation_families']}
base=make_recall(rcfg,tok,oldrec);filler=tok.encode(' The office opened early and a visitor read the timetable.',add_special_tokens=False)
# Facts/query are reconstructed explicitly from audited key/color metadata below; exact padding is token based.
write(out/'base-generator-rows.json',base)
for role,lo,hi in [('calibration',0,cfg['calibration_families']),('discovery',cfg['calibration_families'],cfg['calibration_families']+cfg['discovery_families']),('confirmation',cfg['calibration_families']+cfg['discovery_families'],sum(cfg[k+'_families'] for k in ('calibration','discovery','confirmation')))]:
 part=[]
 for r in base[2*lo:2*hi]:
  # Keep original fact/query text exactly; insert delay immediately before original query suffix.
  # Generator records query_tokens separately only via query_start; derive suffix by verified query string.
  text=tok.decode(r['tokens']);marker='\n\n'
  assert marker in text,r.keys()
  before,query=text.rsplit(marker,1);factids=tok.encode(before,add_special_tokens=False);queryids=tok.encode(marker+query,add_special_tokens=False)
  for delay in cfg['delays']:
   ids=factids+(filler*((delay+len(filler)-1)//len(filler)))[:delay]+queryids
   nulltext=tok.decode(r['null_tokens']);nb,nq=nulltext.rsplit(marker,1);nullids=tok.encode(nb,add_special_tokens=False)+(filler*((delay+len(filler)-1)//len(filler)))[:delay]+tok.encode(marker+nq,add_special_tokens=False)
   rr={**r,'null_tokens':nullids,'null_sha256':token_hash(nullids),'query_target_distance':len(ids)-r['target_fact_offset'],'id':r['id'].replace('phase3a/','phase3e/')+f'/delay{delay}','family_id':r['family_id'].replace('phase3a/','phase3e/'),'tokens':ids,'input_sha256':token_hash(ids),'delay_inserted_tokens':delay,'role':role}
   part.append(rr)
 (out/f'recall-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in part))
write(out/'summary.json',{'status':'PASS','files':{p.name:sha(p) for p in out.glob('*.jsonl')},'exact_old_exclusion':True,'scope':'Unused WikiText validation/test articles and unseen recall entity families; not near-duplicate/pretraining exclusion.'});seal(out)
