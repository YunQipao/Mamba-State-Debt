"""Fresh PTB training and unused short-article validation; CPU only."""
import hashlib,json,random,sys,re
from common import *
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import articles,token_hash,make_recall

def main():
 cfg,out=init('results/phase3e/training-data-v2',['research/phase3e/TRAINING_PROTOCOL.md','assets/data/phase3e/ptb.train.txt','results/phase3e/importance-v1/mappings.json'],cuda=False);known=set();prefixes=set();oldrec=[];paths=[]
 for top in ('assets/data','assets/recall_review_v1','results/phase3a','results/phase3b0','results/phase3d','results/phase3e/data-v2'):
  for p in (ROOT/top).rglob('*.jsonl'):
   if p.name.startswith('._') or p.stat().st_size>100_000_000:continue
   paths.append(str(p.relative_to(ROOT)))
   for line in p.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not isinstance(r,dict):continue
    if 'document_sha256' in r:known.add(r['document_sha256'])
    if 'tokens' in r and isinstance(r['tokens'],list):prefixes.add(token_hash(r['tokens'][:257]))
    if 'key_strings' in r:oldrec.append(r)
 tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);rng=random.Random(cfg['seed']);validation=[];arrow=next((ROOT/'assets/data').rglob('wikitext-train.arrow'))
 for i,text in enumerate(articles(Dataset.from_file(str(arrow)))):
  h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest();ids=tok.encode(text,add_special_tokens=False)
  if h in known or len(ids)<257 or token_hash(ids[:257]) in prefixes:continue
  ids=ids[:257];validation.append({'id':f'phase3e/validation-short/{i}','task':'wiki','tokens':ids,'document_sha256':h,'input_sha256':token_hash(ids)})
 assert len(validation)==8,len(validation)
 text=(ROOT/'assets/data/phase3e/ptb.train.txt').read_text();tokens=tok.encode(text,add_special_tokens=False);pool=[]
 for pos in range(0,len(tokens)-256,256):
  ids=tokens[pos:pos+257];h=token_hash(ids)
  if h in prefixes:continue
  pool.append({'id':f'phase3e/ptb/{pos}','task':'wiki','tokens':ids,'input_sha256':h})
 rng.shuffle(pool);assert len(pool)>=1024;pool=pool[:1024]
 rcfg={'recall_seed':cfg['seed']+5,'recall_prefix':128,'recall_gap':128,'recall_terminal_context':128,'discovery_families':256,'confirmation_families':32};base=make_recall(rcfg,tok,oldrec);filler=tok.encode(' The office opened early and a visitor read the timetable.',add_special_tokens=False);memory=[]
 for i,r in enumerate(base):
  decoded=tok.decode(r['tokens']);before,query=decoded.rsplit('\n\n',1);facts=re.findall(r'The access color for [^\n]+? is (?:red|blue|green|yellow)[.]',before);assert len(facts)==4
  factids=tok.encode('\n'+'\n'.join(facts),add_special_tokens=False);qids=tok.encode('\n\n'+query,add_special_tokens=False)
  for delay in (32,128):
   n=256-len(factids)-len(qids)-delay;assert n>=0
   pad=lambda k:(filler*((k+len(filler)-1)//len(filler)))[:k]
   ids=pad(n)+factids+pad(delay)+qids+[r['target_token']];assert len(ids)==257
   memory.append({**r,'id':r['id'].replace('phase3a/','phase3e/train-new/')+f'/{delay}','family_id':r['family_id'].replace('phase3a/','phase3e/train-new/'),'tokens':ids,'input_sha256':token_hash(ids),'delay_inserted_tokens':delay,'supervised_answer_in_tokens':True,'role':'train' if i<512 else 'validation'})
 for label,rs in [('language-train',pool),('language-validation',validation),('memory-train',[r for r in memory if r['role']=='train']),('memory-validation',[r for r in memory if r['role']=='validation'])]:
  (out/f'{label}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rs))
 write(out/'summary.json',{'status':'PASS','ptb_source_commit':'76870253cfca069477f06b7056af87f98490b6eb','ptb_sha256':sha(ROOT/'assets/data/phase3e/ptb.train.txt'),'ptb_tokens':len(tokens),'natural_train_windows':1024,'short_validation_documents':8,'memory_train_families':256,'memory_validation_families':32,'old_manifests':{p:sha(ROOT/p) for p in paths},'files':{p.name:sha(p) for p in out.glob('*.jsonl')},'scope':'Exact article/key/window exclusions. PTB is preprocessed news, unlike original WikiText training; no near-duplicate/pretraining claim.'});seal(out)
if __name__=='__main__':main()
