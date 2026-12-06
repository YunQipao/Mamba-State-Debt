"""Reconstruct ALL tracked artifacts at original Git, including research sources."""
import argparse,hashlib,importlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from review_provenance import sha,write

def blob(head,path):
 p=subprocess.run(['git','-C',str(ROOT),'cat-file','blob',head+':'+path],capture_output=True)
 return p.stdout if p.returncode==0 else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--allow-partials',action='store_true');p.add_argument('directories',nargs='+');a=p.parse_args()
 rows=[];cache={}
 for directory in a.directories:
  out=ROOT/directory;errors=[]
  try:
   if not (out/'provenance.json').exists():
    assert a.allow_partials
    ledger=json.loads((ROOT/'results/phase3e/failure-ledger-v2/summary.json').read_text());assert directory in {r['directory'] for r in ledger['partial_runs'] if not r['original_provenance_present']}
    for path in out.rglob('*'):
     if path.is_file():
      m=ledger['files'][str(path.relative_to(ROOT))];assert sha(path)==m['sha256'] and path.stat().st_size==m['bytes']
    rows.append({'directory':directory,'status':'NO_ORIGINAL_PROVENANCE_FORENSIC_ONLY','recorded_git':None,'original_completion_seal_present':False});continue
   rec=json.loads((out/'provenance.json').read_text());head=rec['git_commit'];assert rec['schema']==2 and len(head)==40
   assert rec['critical_source_clean'] is True
   assert hashlib.sha256(json.dumps(rec['config'],sort_keys=True).encode()).hexdigest()==rec['config_sha256']
   for path,h in rec['critical_file_sha256'].items():assert hashlib.sha256(blob(head,path)).hexdigest()==h,path
   for path,m in rec['artifact_sha256'].items():
    source=blob(head,path)
    if source is not None:actual=hashlib.sha256(source).hexdigest();size=len(source)
    else:
     if path not in cache:cache[path]=(sha(ROOT/path),(ROOT/path).stat().st_size)
     actual,size=cache[path]
    assert actual==m['sha256'] and size==m['bytes'],path
   for name,m in rec['executing_modules'].items():
    key='module:'+name
    if key not in cache:cache[key]=sha(importlib.import_module(name).__file__)
    assert cache[key]==m['sha256'],key
   partial=not (out/'seal.json').exists()
   if partial:
    assert a.allow_partials,'Original completion seal absent'
    ledger=json.loads((ROOT/'results/phase3e/failure-ledger-v2/summary.json').read_text())
    assert directory in {r['directory'] for r in ledger['partial_runs']}
    for path in out.rglob('*'):
     if path.is_file():
      m=ledger['files'][str(path.relative_to(ROOT))];assert sha(path)==m['sha256'] and path.stat().st_size==m['bytes'],str(path)
   else:
    seal=json.loads((out/'seal.json').read_text())
    assert set(seal['files'])=={str(x.relative_to(out)) for x in out.rglob('*') if x.is_file() and x.name!='seal.json'}
    for path,m in seal['files'].items():assert sha(out/path)==m['sha256'] and (out/path).stat().st_size==m['bytes'],path
   for attempt in [rec,*[json.loads(x.read_text()) for x in out.glob('attempt-provenance-*')]]:
    if 'execution_options' in attempt:
     assert attempt['execution_options']['resume_requested']==('--resume' in attempt['command'])==attempt['config']['resume']
     assert hashlib.sha256(json.dumps({k:v for k,v in attempt['config'].items() if k!='resume'},sort_keys=True).encode()).hexdigest()==attempt['protocol_sha256']
     for key in ('git_commit','critical_file_sha256','artifact_sha256','executing_modules','active_combined_forward_bindings','protocol_sha256'):assert attempt[key]==rec[key],key
   rows.append({'directory':directory,'status':'PARTIAL_INTEGRITY_VERIFIED' if partial else 'PASS','recorded_git':head,'tracked_artifacts_reconstructed':True,'original_completion_seal_present':not partial})
  except Exception as exc:rows.append({'directory':directory,'status':'FAIL','error':repr(exc)})
 accepted={'PASS','PARTIAL_INTEGRITY_VERIFIED','NO_ORIGINAL_PROVENANCE_FORENSIC_ONLY'}
 write(ROOT/a.output,{'status':'PASS' if all(r['status'] in accepted for r in rows) else 'FAIL','runs':rows,
  'scope':'Integrity/source verification only; does not turn failed science/numerics into success. Original provenance/seals retained.'})
 print(json.dumps(rows));assert all(r['status'] in accepted for r in rows)
if __name__=='__main__':main()
