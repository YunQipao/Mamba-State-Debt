"""New independent entity banks for the explicitly prospective path-memory extension."""
from hcommon import *
from transformers import AutoTokenizer
from prepare_phase3a_data import make_recall,token_hash

def main():
 cfg,out=init('results/phase3h/path-data-v1',['research/phase3h/PATH_MEMORY_PROTOCOL.md'],cuda=False,spec={'generation_seed':CFG['seed']+367,'families':64});tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);old=[];known=set();inputs={}
 for top in ('assets/data','assets/recall_review_v1',*[f'results/phase3{s}' for s in ('a','b0','c','d','e','f','g','h')]):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100000000 or '/path-data-' in str(p):continue
   found_keys=False
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if isinstance(r,dict) and r.get('key_strings'):
     found_keys=True;known.update(r['key_strings'])
     if all("'s " in k for k in r['key_strings']):old.append(r)
   if found_keys:inputs[str(p.relative_to(ROOT))]=sha(p)
 rc={'recall_seed':cfg['generation_seed'],'recall_prefix':128,'recall_gap':128,'recall_terminal_context':128,'discovery_families':128,'confirmation_families':4};base=make_recall(rc,tok,old);filler=tok.encode(' A visitor checked the timetable and closed the office window.',add_special_tokens=False)
 def pad(n):return (filler*((n+len(filler)-1)//len(filler)))[:n]
 records=[];newkeys=set()
 for fam in range(64):
  keys=base[2*fam]['key_strings'][:5];assert not set(keys)&known;assert not set(keys)&newkeys;newkeys.update(keys)
  for task,relation,labels in [('color','color',['red','blue','green','yellow']),('digit','code',['1','2','3','4']),('direction','direction',['north','south','east','west'])]:
   labelids=[tok.encode(' '+v,add_special_tokens=False) for v in labels];assert all(len(x)==1 for x in labelids);labelids=[x[0] for x in labelids];target=fam%4;partner=(target+1)%4;values=[(j+fam//4)%4 for j in range(4)]
   for variant in (0,1):
    vals=values.copy()
    if variant:vals[target],vals[partner]=vals[partner],vals[target]
    ft=tok.encode(''.join(f'\nThe registered {relation} for {k} is {labels[v]}.' for k,v in zip(keys,vals)),add_special_tokens=False);query=tok.encode(f'\n\nThe registered {relation} for {keys[target]} is',add_special_tokens=False);prefix=pad(64);gap=ft+pad(128);ids=prefix+gap+query;records.append({'id':f'phase3h/path/{fam}/{variant}/{task}','family_id':f'phase3h/path/{fam}','variant':variant,'task':task,'tokens':ids,'target_token':labelids[vals[target]],'counterfactual_token':labelids[vals[partner]],'key_strings':keys,'prefix_end':64,'query_start':64+len(gap),'input_sha256':token_hash(ids)})
 (out/'memory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records));finish(out,{'status':'PASS','families':64,'rows':len(records),'old_key_overlap':0,'old_input_manifests_sha256':hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),'scope':'New keys including exact A–H exclusions; no previous scores used. Same registered template distribution, not template-out-of-domain.'})
if __name__=='__main__':main()
