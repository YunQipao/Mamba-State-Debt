"""New independent256-example SPAR-R probe, never taking G confirmation prompts."""
from common import *
from datasets import Dataset
from transformers import AutoTokenizer
from prepare_phase3a_data import token_hash

def main():
 data='results/phase3g/data-v2';arrow=next((ROOT/'assets/data/hf').rglob('lambada_openai-test.arrow'));cfg,out=init('results/phase3g/probe-data-v1',[data+'/summary.json',data+'/seal.json',str(arrow.relative_to(ROOT))],cuda=False);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);old=set()
 paths=[ROOT/p for p in json.loads((ROOT/data/'summary.json').read_text())['old_manifests']]+list((ROOT/data).glob('*.jsonl'))
 for p in paths:
  for line in p.read_text().splitlines():
   try:r=json.loads(line)
   except ValueError:continue
   if isinstance(r,dict) and isinstance(r.get('tokens'),list):old.add(token_hash(r['tokens']));old.add(token_hash(r['tokens'][:257]))
 result=[]
 for i,r in enumerate(Dataset.from_file(str(arrow))):
  prompt,answer=r['text'].rsplit(' ',1);ids=tok.encode(prompt,add_special_tokens=False)
  if not ids or len(ids)>768 or token_hash(ids) in old or token_hash(ids[:257]) in old:continue
  result.append({'id':f'phase3g/spar-probe/{i}','task':'lambada','tokens':ids,'target':tok.encode(' '+answer,add_special_tokens=False),'input_sha256':token_hash(ids)})
  if len(result)==256:break
 assert len(result)==256;(out/'lambada.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result));write(out/'summary.json',{'status':'PASS','samples':256,'all_recorded_old_and_G_role_prompt_overlap':0,'source_arrow_sha256':sha(arrow),'scope':'Prospectively reserved independent retrieval calibration, not confirmation outcomes; official probe size/k6/rp8, different disjoint prompts.'});seal(out)
if __name__=='__main__':main()
