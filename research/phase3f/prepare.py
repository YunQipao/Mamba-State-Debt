"""Generate all roles without model prediction; exact historical exclusion."""
import hashlib,random,re,itertools
from common import *
from transformers import AutoTokenizer
from datasets import Dataset
from prepare_phase3a_data import articles,token_hash,make_recall

def main():
 cfg,out=init('results/phase3f/data-v1',[cfgpath for cfgpath in ['assets/data/phase3f/wiki103-train0.parquet']],cuda=False)
 assert sha(ROOT/cfg['source'])=='74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212'
 tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);known=set();prefix=set();oldrec=[];oldprompts=set();files=[]
 for top in ('assets/data','assets/recall_review_v1','results/phase3a','results/phase3b0','results/phase3c','results/phase3d','results/phase3e'):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100_000_000:continue
   files.append(str(p.relative_to(ROOT)))
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not isinstance(r,dict):continue
    if 'document_sha256' in r:known.add(r['document_sha256'])
    if isinstance(r.get('tokens'),list):prefix.add(token_hash(r['tokens'][:257]));oldprompts.add(token_hash(r['tokens']))
    if 'key_strings' in r:oldrec.append(r)
 rng=random.Random(cfg['seed']);natural=[];source=Dataset.from_parquet(str(ROOT/cfg['source']))
 for i,text in enumerate(articles(source)):
  h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
  if h in known:continue
  ids=tok.encode(text,add_special_tokens=False)
  if len(ids)<1025 or token_hash(ids[:257]) in prefix:continue
  natural.append({'id':f'phase3f/wiki/{i}','task':'wiki','document_sha256':h,'tokens':ids[:1025],'input_sha256':token_hash(ids[:1025])})
  if len(natural)>=800:break
 rng.shuffle(natural);cursor=0;rolehash={};manifest={}
 for role,count in [('calibration',8),('discovery',8),('validation',16),('confirmation',64),('train',256)]:
  group=natural[cursor:cursor+count];assert len(group)==count;cursor+=count;rolehash[role]={r['document_sha256'] for r in group};result=[]
  for r in group:
   if role=='train':
    for offset in range(0,1024,256):
     ids=r['tokens'][offset:offset+257];assert len(ids)==257;assert token_hash(ids) not in prefix
     result.append({**r,'id':r['id']+f'/chunk{offset}','tokens':ids,'input_sha256':token_hash(ids)})
   else:
    ids=r['tokens'][:513];result.append({**r,'tokens':ids,'input_sha256':token_hash(ids)})
  (out/f'language-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result));manifest[role]={'documents':count,'rows':len(result)}
 assert all(not rolehash[a]&rolehash[b] for a in rolehash for b in rolehash if a!=b)
 rc={'recall_seed':cfg['seed']+11,'recall_prefix':128,'recall_gap':128,'recall_terminal_context':128,'discovery_families':256+32+8+16,'confirmation_families':128};base=make_recall(rc,tok,oldrec);filler=tok.encode(' A person checked the timetable and closed the window.',add_special_tokens=False);pad=lambda n:(filler*((n+len(filler)-1)//len(filler)))[:n];colors=['red','blue','green','yellow'];digits=['1','2','3','4'];allkeys=set();offset=0;families={}
 for role,count in [('train',256),('validation',32),('calibration',8),('discovery',16),('confirmation',128)]:
  result=[];families[role]=set()
  for idx,old in enumerate(base[2*offset:2*(offset+count)]):
   text=tok.decode(old['tokens']);facts=re.findall(r'The access color for (.+?) is (red|blue|green|yellow)[.]',text);assert len(facts)==4
   values=[colors.index(v) for k,v in facts];keys=[k for k,v in facts];target=old['target_key_index'] if 'target_key_index' in old else next(j for j,k in enumerate(keys) if k==old['query_key']) if 'query_key' in old else None
   query=text.rsplit('\n\n',1)[1]
   if target is None:target=next(j for j,k in enumerate(keys) if k in query)
   family=f'phase3f/{role}/family{idx//2}';families[role].add(family)
   for task,labels,relation in [('color',colors,'color'),('digit',digits,'code')]:
    if role=='train' and task!='color':continue
    labelids=[tok.encode(' '+v,add_special_tokens=False) for v in labels];assert all(len(x)==1 for x in labelids);labelids=[x[0] for x in labelids]
    for delay in ([32,128] if role in ('train','validation') else cfg['delays']):
     if role in ('train','calibration'):
      facttext='\n'.join(f'The access {relation} for {k} is {labels[v]}.' for k,v in zip(keys,values));qtext=f'\n\nThe access {relation} for {keys[target]} is'
     else:
      facttext='\n'.join(f'The recorded {relation} for {k} is {labels[v]}.' for k,v in zip(keys,values));qtext=f'\n\nThe recorded {relation} for {keys[target]} is'
     ft=tok.encode('\n'+facttext,add_special_tokens=False);qt=tok.encode(qtext,add_special_tokens=False);nt=tok.encode(qtext.replace(keys[target],old['key_strings'][4]),add_special_tokens=False);pre=256-len(ft)-delay-len(qt) if role in ('train','validation') else 32;assert pre>=0
     ids=pad(pre)+ft+pad(delay)+qt;boundary=len(ids)-len(qt);rr={'id':family+f'/{idx%2}/{task}/{delay}','family_id':family,'task':task,'tokens':ids,'null_tokens':pad(pre)+ft+pad(delay)+nt,'target_token':labelids[values[target]],'corrupt_target':labelids[values[(target+1)%4]],'label_ids':labelids,'key_strings':keys+[old['key_strings'][4]],'facts_end':pre+len(ft),'query_start':boundary,'target_index':target,'values':values,'delay_inserted_tokens':delay,'input_sha256':token_hash(ids),'role':role,'template':'access' if role in ('train','calibration') else 'recorded','query_tokens':qt}
     if role in ('train','validation'):rr['tokens']=ids+[rr['target_token']];rr['input_sha256']=token_hash(rr['tokens'])
     assert role not in ('train','validation') or len(rr['tokens'])==257
     result.append(rr)
     if role=='confirmation':
      t2=(target+1)%4;q2=tok.encode(f'\nThe recorded {relation} for {keys[t2]} is',add_special_tokens=False);mi=ids+[rr['target_token']]+q2;result.append({**rr,'id':rr['id']+'/query2','tokens':mi,'target_token':labelids[values[t2]],'query_number':2,'input_sha256':token_hash(mi)})
  offset+=count;(out/f'memory-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
  ks={k for r in result for k in r['key_strings']};assert not allkeys&ks;allkeys|=ks
 # Unused original LAMBADA prompts, complete next word.
 arrow=next((ROOT/'assets/data/hf').rglob('lambada_openai-test.arrow'));lam=[]
 for i,r in enumerate(Dataset.from_file(str(arrow))):
  text=r['text'];prompt,answer=text.rsplit(' ',1);ids=tok.encode(prompt,add_special_tokens=False);target=tok.encode(' '+answer,add_special_tokens=False)
  if not ids or len(ids)>768 or token_hash(ids) in oldprompts or token_hash(ids[:257]) in prefix:continue
  lam.append({'id':f'phase3f/lambada/{i}','task':'lambada','tokens':ids,'target':target,'input_sha256':token_hash(ids)});
  if len(lam)==64:break
 assert len(lam)==64;(out/'lambada-confirmation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in lam))
 write(out/'summary.json',{'status':'PASS','natural_roles':manifest,'source_dataset_commit':'b08601e04326c79dfdd32d625aee71d232d685c3','source_sha256':sha(ROOT/cfg['source']),'old_document_fingerprints':len(known),'old_prefixes':len(prefix),'old_entity_keys':len({k for r in oldrec for k in r['key_strings']}),'old_manifests':{f:sha(ROOT/f) for f in files},'new_entity_keys':len(allkeys),'language_template':'WikiText103 raw; historical normalized article/first257 exclusion','memory_templates':'access train/cal, recorded validation/discovery/confirmation; digit held out from training; exact disjoint entities; not vocabulary-disjoint','scope':'Exact overlap exclusion, not near-duplicate/pretraining exclusion; query2 teacher forced answer1 is secondary.'});seal(out)
if __name__=='__main__':main()
