"""Fresh document/entity roles, frozen before any I model outputs."""
import random,re,itertools,hashlib
from icommon import *
from transformers import AutoTokenizer
from datasets import Dataset
from prepare_phase3a_data import articles,token_hash,make_recall

def main():
 source='assets/data/phase3f/wiki103-train0.parquet';cfg,out=init(CFG['data'],[source],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);known=set();oldinputs=set();oldrec=[];oldkeys=set();sources={}
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f','g','h')]):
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
 for i,text in enumerate(articles(Dataset.from_parquet(str(ROOT/source),cache_dir=str(ROOT/'assets/data/phase3i/hf-cache')))):
  h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest();title=next((x.strip().casefold() for x in text.splitlines() if re.match(r'^= [^=].* =$',x.strip())),None);title=' '.join(title.split()) if title else None
  if h in known or title in oldtitles:continue
  ids=tok.encode(text,add_special_tokens=False)
  if len(ids)<1025 or token_hash(ids[:257]) in oldinputs:continue
  pool.append({'id':f'phase3i/wiki/{i}','task':'wiki','document_sha256':h,'title':title,'tokens':ids[:513],'input_sha256':token_hash(ids[:513])})
  if len(pool)==400:break
 assert len(pool)==400;rng=random.Random(cfg['seed']);rng.shuffle(pool);cursor=0;docsets={}
 for role,count in [('calibration',4),('discovery',24),('confirmation',160),('discovery370',8),('confirmation370',80)]:
  rr=pool[cursor:cursor+count];cursor+=count;docsets[role]={r['document_sha256'] for r in rr};(out/f'language-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
 total=4+32+16;rc={'recall_seed':cfg['seed']+31,'recall_prefix':128,'recall_gap':128,'recall_terminal_context':128,'discovery_families':2*total,'confirmation_families':4};base=make_recall(rc,tok,oldrec);filler=tok.encode(' A visitor checked the timetable and closed the office window.',add_special_tokens=False)
 def pad(n):return (filler*((n+len(filler)-1)//len(filler)))[:n]
 rolekeys={};offset=0;parser_count=0
 for role,count in [('discovery',4),('confirmation',32),('generation',16)]:
  records=[];rolekeys[role]=set()
  for fam in range(count):
   keys=base[4*(offset+fam)]['key_strings'][:4]+base[4*(offset+fam)+2]['key_strings'][:5];assert not set(keys)&oldkeys;rolekeys[role].update(keys)
   for task,labels in [('color',['red','blue','green','yellow']),('digit',['1','2','3','4']),('shipping',['Paris','Rome','London','Berlin'])]:
    labelids=[tok.encode(' '+v,add_special_tokens=False) for v in labels];assert all(len(v)==1 for v in labelids),(task,labelids);labelids=[v[0] for v in labelids];facts_count=2 if role=='generation' else 4;target=fam%facts_count;partner=(target+1)%facts_count;values=[(j+fam//4)%4 for j in range(facts_count)]
    def statement(k,v):return f'\nThe parcel marked {k} was shipped to {v}.' if task=='shipping' else f'\nThe registered {"color" if task=="color" else "code"} for {k} is {v}.'
    def question(k):return f'\n\nThe parcel marked {k} was shipped to' if task=='shipping' else f'\n\nThe registered {"color" if task=="color" else "code"} for {k} is'
    for variant in (0,1):
     vals=values.copy()
     if variant:vals[target],vals[partner]=vals[partner],vals[target]
     facts=tok.encode(''.join(statement(k,labels[v]) for k,v in zip(keys,vals)),add_special_tokens=False);query=tok.encode(question(keys[target]),add_special_tokens=False);nullquery=tok.encode(question(keys[8]),add_special_tokens=False)
     for place in ('prefix',) if role=='generation' else ('prefix','gap'):
      prefix=pad(32)+(facts if place=='prefix' else [])+pad(32);gap=(facts if place=='gap' else [])+pad(64);ids=prefix+gap+query;null=prefix+gap+nullquery;r={'id':f'phase3i/{role}/{fam}/{variant}/{task}/{place}','family_id':f'phase3i/{role}/{fam}','variant':variant,'task':task,'placement':place,'tokens':ids,'null_tokens':null,'target_token':labelids[vals[target]],'counterfactual_token':labelids[vals[partner]],'target_text':labels[vals[target]],'counterfactual_text':labels[vals[partner]],'label_ids':labelids,'label_texts':labels,'key_strings':keys,'facts':facts_count,'delay':64,'prefix_end':len(prefix),'query_start':len(prefix)+len(gap),'input_sha256':token_hash(ids),'null_sha256':token_hash(null)}
      if role=='generation':r.update(second_query=tok.encode(question(keys[partner]),add_special_tokens=False),second_target_text=labels[vals[partner]],second_target_token=labelids[vals[partner]])
      assert r['target_token']!=r['counterfactual_token'];records.append(r);parser_count+=1
  offset+=count;(out/f'memory-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
 for ss in (docsets,rolekeys):assert all(not ss[a]&ss[b] for a,b in itertools.combinations(ss,2))
 finish(out,{'status':'PASS','source_sha256':sha(ROOT/source),'old_input_manifest_sha256':hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(),'old_input_files':len(sources),'old_exact_documents':len(known),'old_titles':len(oldtitles),'old_entities':len(oldkeys),'role_documents':{k:len(v) for k,v in docsets.items()},'role_entities':{k:len(v) for k,v in rolekeys.items()},'memory_rows':parser_count,'exact_role_and_old_overlap':0,'scope':'All A-H serialized samples including retained invalid initial banks excluded. No pretraining or near-duplicate proof. Shipping is a different relation/template, not an official realistic-task benchmark; generation has2 facts, not4.'})
if __name__=='__main__':main()
