"""New fixed H roles; old exact document/token/entity exclusion and independent parsing."""
import random,re,itertools,hashlib
from hcommon import *
from transformers import AutoTokenizer
from datasets import Dataset
from prepare_phase3a_data import articles,token_hash,make_recall

def main():
 source='assets/data/phase3f/wiki103-train0.parquet';cfg,out=init(CFG['data'],[source],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);known=set();oldinputs=set();oldrec=[];oldkeys=set();sources={}
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f','g')]):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100000000:continue
   sources[str(p.relative_to(ROOT))]=sha(p)
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not isinstance(r,dict):continue
    if 'document_sha256' in r:known.add(r['document_sha256'])
    if isinstance(r.get('tokens'),list):oldinputs.add(token_hash(r['tokens'][:257]));oldinputs.add(token_hash(r['tokens']))
    if 'key_strings' in r:
     oldkeys.update(r['key_strings'])
     if all("'s " in k for k in r['key_strings']):oldrec.append(r)
 oldtitles=set()
 for p in (ROOT/'assets/data/hf/Salesforce___wikitext').rglob('*.arrow'):
  for text in articles(Dataset.from_file(str(p))):
   title=next((x.strip().casefold() for x in text.splitlines() if re.match(r'^= [^=].* =$',x.strip())),None)
   if title:oldtitles.add(' '.join(title.split()))
 pool=[]
 for i,text in enumerate(articles(Dataset.from_parquet(str(ROOT/source),cache_dir=str(ROOT/'assets/data/phase3h/hf-cache')))):
  h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest();title=next((x.strip().casefold() for x in text.splitlines() if re.match(r'^= [^=].* =$',x.strip())),None);title=' '.join(title.split()) if title else None
  if h in known or title in oldtitles:continue
  ids=tok.encode(text,add_special_tokens=False)
  if len(ids)<1025 or token_hash(ids[:257]) in oldinputs:continue
  pool.append({'id':f'phase3h/wiki/{i}','task':'wiki','document_sha256':h,'title':title,'tokens':ids[:513],'input_sha256':token_hash(ids[:513])})
  if len(pool)==300:break
 assert len(pool)==300;rng=random.Random(cfg['seed']);rng.shuffle(pool);cursor=0;docsets={}
 for role,count in [('calibration',4),('discovery',8),('confirmation',80)]:
  rr=pool[cursor:cursor+count];cursor+=count;docsets[role]={r['document_sha256'] for r in rr};(out/f'language-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
 total=8+512+4+64;rc={'recall_seed':cfg['seed']+13,'recall_prefix':128,'recall_gap':128,'recall_terminal_context':128,'discovery_families':2*total,'confirmation_families':4};base=make_recall(rc,tok,oldrec);filler=tok.encode(' A visitor checked the timetable and closed the office window.',add_special_tokens=False)
 def pad(n):return (filler*((n+len(filler)-1)//len(filler)))[:n]
 rolekeys={};offset=0;parser_count=0
 for role,count in [('discovery',8),('confirmation',512),('history-discovery',4),('history-confirmation',64)]:
  records=[];rolekeys[role]=set()
  for fam in range(count):
   keys=base[4*(offset+fam)]['key_strings'][:4]+base[4*(offset+fam)+2]['key_strings'][:5];assert not set(keys)&oldkeys;rolekeys[role].update(keys)
   for task,relation,labels in [('color','color',['red','blue','green','yellow']),('digit','code',['1','2','3','4']),('direction','direction',['north','south','east','west'])]:
    labelids=[tok.encode(' '+v,add_special_tokens=False) for v in labels];assert all(len(v)==1 for v in labelids);labelids=[v[0] for v in labelids];target=fam%4;partner=(target+1)%4;values=[(j+fam//4)%4 for j in range(4)]
    for variant in (0,1):
     vals=values.copy()
     if variant:vals[target],vals[partner]=vals[partner],vals[target]
     facts=tok.encode(''.join(f'\nThe registered {relation} for {k} is {labels[v]}.' for k,v in zip(keys,vals)),add_special_tokens=False);query=tok.encode(f'\n\nThe registered {relation} for {keys[target]} is',add_special_tokens=False);nullquery=tok.encode(f'\n\nThe registered {relation} for {keys[8]} is',add_special_tokens=False)
     for place in ('prefix','gap','both') if role.startswith('history') else ('gap',):
      prefix=pad(32)+(facts if place in ('prefix','both') else [])+pad(32);gap=(facts if place in ('gap','both') else [])+pad(128);ids=prefix+gap+query;parsed=dict(re.findall(r'The registered '+relation+r' for (.+?) is ([^.]+)[.]',tok.decode(ids)));assert parsed[keys[target]]==labels[vals[target]];parser_count+=1
      r={'id':f'phase3h/{role}/{fam}/{variant}/{task}/{place}','family_id':f'phase3h/{role}/{fam}','variant':variant,'task':task,'placement':place,'tokens':ids,'null_tokens':prefix+gap+nullquery,'target_token':labelids[vals[target]],'counterfactual_token':labelids[vals[partner]],'label_ids':labelids,'key_strings':keys,'facts':4,'delay':128,'prefix_end':len(prefix),'query_start':len(prefix)+len(gap),'input_sha256':token_hash(ids)};assert r['target_token']!=r['counterfactual_token'];records.append(r)
  offset+=count;(out/f'memory-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
 for ss in (docsets,rolekeys):assert all(not ss[a]&ss[b] for a,b in itertools.combinations(ss,2))
 finish(out,{'status':'PASS','source_sha256':sha(ROOT/source),'old_input_manifest_sha256':hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(),'old_input_files':len(sources),'old_titles':len(oldtitles),'old_exact_exclusions':len(known),'old_key_exclusions':len(oldkeys),'role_documents':{k:len(v) for k,v in docsets.items()},'role_entities':{k:len(v) for k,v in rolekeys.items()},'memory_parser_rows':parser_count,'role_and_old_exact_overlap':0,'scope':'Source scan fixed before H model outputs; exact normalized-document/token-prefix/entity exclusion, not near-duplicate/pretraining proof. History task writes target before/during/both; same facts repeated for both, not a fixed-token matched contrast between placements.'});print('H data prepared',parser_count,flush=True)
if __name__=='__main__':main()
