"""Additional same-article-title exclusion audit across WikiText2/103 versions."""
import argparse,hashlib,re
from common import *
from datasets import Dataset
from prepare_phase3a_data import articles

def title(text):
 lines=[x.strip() for x in text.splitlines() if x.strip()];h=next((x for x in lines if re.match(r'^= [^=].* =$',x)),None);return ' '.join(h.split()).casefold() if h else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1';cfg,out=init(a.output,[str(p.relative_to(ROOT)) for p in (ROOT/data).glob('language-*.jsonl')],cuda=False);oldtitles=set()
 for arrow in (ROOT/'assets/data/hf/Salesforce___wikitext').rglob('*.arrow'):
  for text in articles(Dataset.from_file(str(arrow))):
   t=title(text)
   if t:oldtitles.add(t)
 identities={}
 for role in ('train','validation','calibration','discovery','confirmation'):
  for r in rows(data+f'/language-{role}.jsonl'):identities.setdefault(int(r['id'].split('/')[2]),[]).append((role,r['document_sha256']))
 selected={};source=Dataset.from_parquet(str(ROOT/cfg['source']),cache_dir=str(ROOT/'assets/data/phase3f/hf-cache'))
 for i,text in enumerate(articles(source)):
  if i in identities:selected[i]={'title':title(text),'article_sha256':hashlib.sha256(' '.join(text.split()).encode()).hexdigest()}
  if len(selected)==len(identities):break
 assert len(selected)==len(identities);overlaps=[]
 for i,entries in identities.items():
  assert all(h==selected[i]['article_sha256'] for role,h in entries)
  if selected[i]['title'] and selected[i]['title'] in oldtitles:overlaps.append({'source_article':i,'roles':sorted({role for role,h in entries}),'title_sha256':hashlib.sha256(selected[i]['title'].encode()).hexdigest()})
 write(out/'summary.json',{'status':'PASS' if not overlaps else 'FAIL','historical_wikitext2_titles':len(oldtitles),'new_articles':len(selected),'overlaps':overlaps,'scope':'All cached WikiText2 train/validation/test titles, including never used. Casefold/whitespace exact; not semantic near-duplicate proof.'});seal(out);assert not overlaps,'Title overlap requires review, no new confirmation allowed'
if __name__=='__main__':main()
