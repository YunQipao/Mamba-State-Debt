"""CPU-only new role/data generation; exclude all recorded A-F exact identities."""
import random,re,itertools,hashlib
from common import *
from transformers import AutoTokenizer
from datasets import Dataset
from prepare_phase3a_data import articles,token_hash,make_recall

def main():
 cfg,out=init('results/phase3g/data-v1',[json.loads((ROOT/'research/phase3g/config.json').read_text())['source']],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);known=set();oldinputs=set();oldrec=[];manifests={}
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f')]):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100000000:continue
   manifests[str(p.relative_to(ROOT))]=sha(p)
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not isinstance(r,dict):continue
    if 'document_sha256' in r:known.add(r['document_sha256'])
    if isinstance(r.get('tokens'),list):oldinputs.add(token_hash(r['tokens']));oldinputs.add(token_hash(r['tokens'][:257]))
    if 'key_strings' in r and all("'s " in k for k in r['key_strings']):oldrec.append(r)
 oldtitles=set()
 for p in (ROOT/'assets/data/hf/Salesforce___wikitext').rglob('*.arrow'):
  for text in articles(Dataset.from_file(str(p))):
   title=next((x.strip().casefold() for x in text.splitlines() if re.match(r'^= [^=].* =$',x.strip())),None)
   if title:oldtitles.add(' '.join(title.split()))
 source=Dataset.from_parquet(str(ROOT/cfg['source']),cache_dir=str(ROOT/'assets/data/phase3g/hf-cache'));pool=[]
 for i,text in enumerate(articles(source)):
  h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest();title=next((x.strip().casefold() for x in text.splitlines() if re.match(r'^= [^=].* =$',x.strip())),None);title=' '.join(title.split()) if title else None
  if h in known or title in oldtitles:continue
  ids=tok.encode(text,add_special_tokens=False)
  if len(ids)<1025 or token_hash(ids[:257]) in oldinputs:continue
  pool.append({'id':f'phase3g/wiki/{i}','task':'wiki','document_sha256':h,'title':title,'tokens':ids[:1025]})
  if len(pool)==400:break
 rng=random.Random(cfg['seed']);rng.shuffle(pool);cursor=0;docsets={}
 for role,count in [('calibration',4),('discovery',8),('validation',16),('confirmation',64),('train',128)]:
  rr=pool[cursor:cursor+count];assert len(rr)==count;cursor+=count;docsets[role]={r['document_sha256'] for r in rr}
  for r in rr:
   r['tokens']=r['tokens'][:1025 if role in ('calibration','train') else 513];r['input_sha256']=token_hash(r['tokens']);assert token_hash(r['tokens'][:257]) not in oldinputs
  (out/f'language-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
 assert all(not docsets[a]&docsets[b] for a,b in itertools.combinations(docsets,2))
 roles=[('calibration',8),('probe',16),('discovery',16),('confirmation',128),('train',128)];total=sum(c for _,c in roles);rc={'recall_seed':cfg['seed']+13,'recall_prefix':128,'recall_gap':128,'recall_terminal_context':128,'discovery_families':2*total,'confirmation_families':0};base=make_recall(rc,tok,oldrec);filler=tok.encode(' A visitor checked the timetable and closed the office window.',add_special_tokens=False);pad=lambda n:(filler*((n+len(filler)-1)//len(filler)))[:n];offset=0;newkeys=set();allids=set();rolekeys={};parserchecks=0
 for role,count in roles:
  result=[];rolekeys[role]=set()
  for fam in range(count):
   # Two independent unused key banks supply eight facts and an absent key.
   keys=base[4*(offset+fam)]['key_strings'][:4]+base[4*(offset+fam)+2]['key_strings'][:5];rolekeys[role].update(keys)
   for task,relation,labels in [('color','color',['red','blue','green','yellow']),('digit','code',['1','2','3','4']),('direction','direction',['north','south','east','west'])]:
    labelids=[tok.encode(' '+v,add_special_tokens=False) for v in labels];assert all(len(x)==1 for x in labelids);labelids=[x[0] for x in labelids]
    for facts,delay in [(4,128)] if role in ('calibration','probe','train') else [(4,32),(4,128),(4,512),(8,128)]:
     target=fam%facts;partner=(target+1)%facts;values=[(j+fam//4)%4 for j in range(facts)]
     for variant in (0,1):
      vals=values.copy()
      if variant:vals[target],vals[partner]=vals[partner],vals[target]
      template='access' if role=='train' else 'registered';segments=[f'\nThe {template} {relation} for {k} is {labels[v]}.' for k,v in zip(keys,vals)];ft=tok.encode(''.join(segments),add_special_tokens=False);qt=tok.encode(f'\n\nThe {template} {relation} for {keys[target]} is',add_special_tokens=False);nt=tok.encode(f'\n\nThe {template} {relation} for {keys[8]} is',add_special_tokens=False);ids=pad(32)+ft+pad(delay)+qt;ident=f'phase3g/{role}/{fam}/{variant}/{task}/{facts}/{delay}';assert ident not in allids;allids.add(ident)
      valuepos=32+len(tok.encode(''.join(segments[:target])+f'\nThe {template} {relation} for {keys[target]} is',add_special_tokens=False));assert ids[valuepos]==labelids[vals[target]]
      parsed=dict(re.findall(r'The (?:access|registered) '+relation+r' for (.+?) is ([^.]+)[.]',tok.decode(ids)));assert len(parsed)==facts and parsed[keys[target]]==labels[vals[target]] and keys[8] not in parsed;parserchecks+=1
      r={'id':ident,'family_id':f'phase3g/{role}/{fam}','variant':variant,'task':task,'tokens':ids,'null_tokens':pad(32)+ft+pad(delay)+nt,'target_token':labelids[vals[target]],'counterfactual_token':labelids[values[partner] if not variant else values[target]],'label_ids':labelids,'key_strings':keys,'facts':facts,'delay':delay,'facts_start':32,'facts_end':32+len(ft),'query_start':32+len(ft)+delay,'value_position':valuepos,'query_tokens':qt,'target_index':target,'input_sha256':token_hash(ids)};assert r['target_token']!=r['counterfactual_token'];result.append(r)
  offset+=count;(out/f'memory-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result));assert not newkeys&rolekeys[role];newkeys|=rolekeys[role]
 assert not newkeys&{k for r in oldrec for k in r['key_strings']}
 arrow=next((ROOT/'assets/data/hf').rglob('lambada_openai-test.arrow'));lam=[]
 for i,r in enumerate(Dataset.from_file(str(arrow))):
  prompt,answer=r['text'].rsplit(' ',1);ids=tok.encode(prompt,add_special_tokens=False)
  if not ids or len(ids)>768 or token_hash(ids) in oldinputs or token_hash(ids[:257]) in oldinputs:continue
  lam.append({'id':f'phase3g/lambada/{i}','family_id':f'phase3g/lambada/{i}','task':'lambada','tokens':ids,'target':tok.encode(' '+answer,add_special_tokens=False),'input_sha256':token_hash(ids)})
  if len(lam)==80:break
 assert len(lam)==80
 for role,rr in [('probe',lam[:16]),('confirmation',lam[16:])]: (out/f'lambada-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
 write(out/'summary.json',{'status':'PASS','source_sha256':sha(ROOT/cfg['source']),'old_manifests':manifests,'old_titles':len(oldtitles),'role_documents':{k:len(v) for k,v in docsets.items()},'old_document_and_title_overlap':0,'old_entity_overlap':0,'role_doc_entity_overlap':0,'independent_parsed_memory_rows':parserchecks,'scope':'New exact holdouts; not uniform corpus sampling, near-duplicate or pretraining exclusion. Paired families across tasks/conditions are not independent units.'});seal(out);print('New G data roles sealed',parserchecks)
if __name__=='__main__':main()
