"""Verify portable derivations/source snapshots without repairing original evidence."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gitsha(commit,path):return hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+path])).hexdigest()
def main():
 checks=[];source=ROOT/'results/phase3i';mapping={'primary-analysis-v1.json':'analyze.py','primary-analysis-linux-v1.json':'analyze.py','memory-pilot-analysis-v2.json':'analyze_functional.py','generation-analysis-v1.json':'analyze_functional.py'}
 for name,script in mapping.items():
  r=json.loads((source/name).read_text());key='analysis_source_sha256' if 'analysis_source_sha256' in r else 'source_sha256';assert gitsha(r['source_git'],'research/phase3i/'+script)==r[key];checks.append({'file':name,'status':'PASS_COMMITTED_SOURCE','sha256':sha(source/name)})
 old=json.loads((source/'memory-pilot-analysis-v1.json').read_text());assert gitsha(old['source_git'],'research/phase3i/analyze_functional.py')!=old['source_sha256'];checks.append({'file':'memory-pilot-analysis-v1.json','status':'UNCOMMITTED_DERIVATION_RETAINED_UNUSED','sha256':sha(source/'memory-pilot-analysis-v1.json'),'replacement':'memory-pilot-analysis-v2.json','reason':'CPU analysis ran before its denominator/seal-check corrections were committed. Predictions untouched, original retained; selected derivation rerun after source commit, same values.'})
 m=source/'matching-v1';s=json.loads((m/'seal.json').read_text())['files']
 for n,v in s.items():assert sha(m/n)==v['sha256']
 receipt=json.loads((m/'receipt.json').read_text());assert gitsha(receipt['source_git'],'research/phase3i/make_lock.py')==receipt['source_sha256']
 for n in ('CONFIRMATION_LOCK.json','PREDICTION_LOCK.json'):assert (m/n).read_bytes()==(ROOT/'research/phase3i'/n).read_bytes()
 def numbers(x):
  if isinstance(x,dict):return sum([numbers(v) for k,v in x.items() if k not in ('source_git','analysis_source_sha256')],[])
  if isinstance(x,list):return sum([numbers(v) for v in x],[])
  return [x] if isinstance(x,float) else []
 a,b=[json.loads((source/n).read_text()) for n in ('primary-analysis-v1.json','primary-analysis-linux-v1.json')];x,y=numbers(a),numbers(b);assert len(x)==len(y);difference=max(abs(i-j) for i,j in zip(x,y));assert difference<1e-10
 lock=json.loads((ROOT/'research/phase3i/LITERATURE_SOURCE_LOCK.json').read_text());assets=ROOT/'assets/phase3i/sources';count=0
 for n,v in lock['official_html'].items():assert sha(assets/(n+'.html'))==v['sha256'];count+=1
 for repo,r in lock['official_code'].items():
  folder=assets/repo.rsplit('/',1)[1]
  for field in ('files','additional_mamba_specific_files'):
   for n,v in r.get(field,{}).items():assert sha(folder/n)==v['sha256'];count+=1
 result={'status':'PASS_WITH_ONE_RETAINED_UNUSED_CPU_DERIVATION','derivations':checks,'primary_mac_linux_max_abs_difference':difference,'official_snapshot_files_checked':count,'matching_receipt_and_locks':'PASS','source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'source_sha256':sha(Path(__file__)),'scope':'Integrity/source only. Does not relabel failed practical-effect/prediction/Full-competence gates. OpenReview403/latest revision not certified by snapshots.'};out=source/'derived-audit-v1.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='derivations'},indent=2))
if __name__=='__main__':main()
