"""Prospective secondary factual load/delay diagnostics; original H inputs immutable."""
from hcommon import *
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash

def main():
 source=CFG['data']+'/memory-history-confirmation.jsonl';cfg,out=init('results/phase3h/secondary-data-v1',[source],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);filler=tok.encode(' A visitor checked the timetable and closed the office window.',add_special_tokens=False)
 def pad(n):return (filler*((n+len(filler)-1)//len(filler)))[:n]
 source_rows=[r for r in rows(source) if r['variant']==0 and r['placement']=='gap' and int(r['family_id'].rsplit('/',1)[1])<16];records=[]
 for r in source_rows:
  fam=int(r['family_id'].rsplit('/',1)[1]);relation,labels={'color':('color',['red','blue','green','yellow']),'digit':('code',['1','2','3','4']),'direction':('direction',['north','south','east','west'])}[r['task']];keys=r['key_strings'];labelids=[tok.encode(' '+s,add_special_tokens=False)[0] for s in labels]
  for facts,delay in [(2,32),(8,128)]:
   target=fam%facts;partner=(target+1)%facts;values=[(j+fam//4)%4 for j in range(facts)]
   for variant in (0,1):
    vals=values.copy()
    if variant:vals[target],vals[partner]=vals[partner],vals[target]
    text=''.join(f'\nThe registered {relation} for {k} is {labels[v]}.' for k,v in zip(keys,vals));ft=tok.encode(text,add_special_tokens=False);query=tok.encode(f'\n\nThe registered {relation} for {keys[target]} is',add_special_tokens=False);prefix=pad(64);gap=ft+pad(delay);ids=prefix+gap+query;records.append({**r,'id':f"{r['family_id']}/{variant}/{r['task']}/secondary/{facts}/{delay}",'variant':variant,'tokens':ids,'target_token':labelids[vals[target]],'counterfactual_token':labelids[vals[partner]],'facts':facts,'delay':delay,'prefix_end':len(prefix),'query_start':len(prefix)+len(gap),'input_sha256':token_hash(ids)})
 assert len(records)==192;(out/'memory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records));finish(out,{'status':'PASS','rows':len(records),'families':16,'conditions':[[2,32],[8,128]],'placement':'gap','scope':'Secondary, fixed before any H confirmation outputs; shares first16 main families and must not inflate independent sample size. No alteration to original data-v2 or primary tests.'})
if __name__=='__main__':main()
