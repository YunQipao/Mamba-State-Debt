"""Audit already-completed secondary token inputs, never mutate stale auxiliary fields."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();source=ROOT/'results/phase3h/secondary-data-v1/memory.jsonl';rr=[json.loads(x) for x in source.read_text().splitlines()];tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);groups={};stale=0
 for r in rr:
  assert hashlib.sha256(json.dumps(r['tokens'],separators=(',',':')).encode()).hexdigest()==r['input_sha256']
  relation={'color':'color','digit':'code','direction':'direction'}[r['task']];prefix=tok.decode(r['tokens'][:r['prefix_end']]);gap=tok.decode(r['tokens'][r['prefix_end']:r['query_start']]);query=tok.decode(r['tokens'][r['query_start']:]);facts=re.findall(r'The registered '+relation+r' for (.+?) is ([^.]+)[.]',gap);key=re.search(r'The registered '+relation+r' for (.+?) is$',query).group(1)
  assert len(facts)==r['facts'] and not re.search(r'The registered '+relation+r' for ',prefix)
  assert tok.encode(' '+dict(facts)[key],add_special_tokens=False)==[r['target_token']]
  assert r['facts'] in (2,8) and r['delay'] in (32,128)
  stale+=int(len(r.get('null_tokens',[]))!=len(r['tokens']))
  groups.setdefault((r['family_id'],r['task'],r['facts'],r['delay']),[]).append(r)
 for group in groups.values():assert len(group)==2 and group[0]['target_token']==group[1]['counterfactual_token'] and group[1]['target_token']==group[0]['counterfactual_token']
 result={'status':'PASS_ACTUAL_INPUTS_WITH_UNUSED_STALE_NULL_FIELD','rows':len(rr),'families':len({r['family_id'] for r in rr}),'stale_null_length_rows':stale,'input_sha256':sha(source),'audit_source_sha256':sha(Path(__file__)),'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'scope':'Actual token/target/placement/swap checked. Inherited null_tokens field belongs to parent4-fact inputs and is not used by history.py; no null-control claim or original rewrite. Shares first16 main families, not independent confirmation.'};out=ROOT/a.output;assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
