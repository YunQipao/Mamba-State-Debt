"""Reconstruct ALL tracked artifacts at original Git, including research sources."""
import argparse,hashlib,importlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from review_provenance import sha,write

class GitBatch:
 def __init__(self):
  self.check=subprocess.Popen(['git','-C',str(ROOT),'cat-file','--batch-check'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
  self.content=subprocess.Popen(['git','-C',str(ROOT),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE);self.cache={}
 def lookup(self,head,path):
  assert '\n' not in path and '\n' not in head
  self.check.stdin.write((head+':'+path+'\n').encode());self.check.stdin.flush();header=self.check.stdout.readline().decode().strip().split()
  if len(header)!=3 or header[1]!='blob':return None
  oid,_,size=header;size=int(size)
  if oid not in self.cache:
   self.content.stdin.write((oid+'\n').encode());self.content.stdin.flush();actual=self.content.stdout.readline().decode().strip().split();assert actual==[oid,'blob',str(size)]
   h=hashlib.sha256();remaining=size
   while remaining:
    chunk=self.content.stdout.read(min(2**20,remaining));assert chunk;h.update(chunk);remaining-=len(chunk)
   assert self.content.stdout.read(1)==b'\n';self.cache[oid]=(h.hexdigest(),size)
  return self.cache[oid]
 def close(self):
  for child in (self.check,self.content):child.stdin.close();child.stdout.close();child.wait()
BATCH=GitBatch()
def manifest(head,path):return BATCH.lookup(head,path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--allow-partials',action='store_true');p.add_argument('--quarantine-registry');p.add_argument('directories',nargs='+');a=p.parse_args()
 rows=[];cache={};registry=json.loads((ROOT/a.quarantine_registry).read_text())['entries'] if a.quarantine_registry else {}
 if a.allow_partials and (ROOT/'results/phase3g/failure-ledger-v1/summary.json').exists():
  ledger=json.loads((ROOT/'results/phase3g/failure-ledger-v1/summary.json').read_text());a.directories=list(dict.fromkeys(a.directories+[r['directory'] for r in ledger['partial_runs']]))
 for directory in a.directories:
  out=ROOT/directory;errors=[];mixed=[];quarantine=registry.get(directory)
  try:
   if not (out/'provenance.json').exists():
    assert a.allow_partials
    ledger=json.loads((ROOT/'results/phase3g/failure-ledger-v1/summary.json').read_text());assert directory in {r['directory'] for r in ledger['partial_runs'] if not r['original_provenance_present']}
    for path in out.rglob('*'):
     if path.is_file():
      m=ledger['files'][str(path.relative_to(ROOT))];assert sha(path)==m['sha256'] and path.stat().st_size==m['bytes']
    rows.append({'directory':directory,'status':'NO_ORIGINAL_PROVENANCE_FORENSIC_ONLY','recorded_git':None,'original_completion_seal_present':False});continue
   rec=json.loads((out/'provenance.json').read_text());head=rec['git_commit'];assert rec['schema']==2 and len(head)==40
   assert rec['critical_source_clean'] is True
   assert hashlib.sha256(json.dumps(rec['config'],sort_keys=True).encode()).hexdigest()==rec['config_sha256']
   for path,h in rec['critical_file_sha256'].items():assert manifest(head,path)[0]==h,path
   for path,m in rec['artifact_sha256'].items():
    source=manifest(head,path)
    if source is not None:actual,size=source
    else:
     if path not in cache:cache[path]=(sha(ROOT/path),(ROOT/path).stat().st_size)
     actual,size=cache[path]
    if actual!=m['sha256'] or size!=m['bytes']:
     assert quarantine and path in {q['path'] for q in quarantine['mismatched_unused_artifacts']},path
     q=next(q for q in quarantine['mismatched_unused_artifacts'] if q['path']==path);assert head==quarantine['recorded_git'] and m['sha256']==q['captured_sha256'];alternate=manifest(q['matching_alternative_git'],path);assert alternate==(m['sha256'],m['bytes']);assert sha(out/'provenance.json')==quarantine['original_provenance_sha256'] and sha(out/'seal.json')==quarantine['original_seal_sha256'];mixed.append(q)
   for name,m in rec['executing_modules'].items():
    key='module:'+name
    if key not in cache:cache[key]=sha(importlib.import_module(name).__file__)
    assert cache[key]==m['sha256'],key
   partial=not (out/'seal.json').exists()
   if partial:
    assert a.allow_partials,'Original completion seal absent'
    ledger=json.loads((ROOT/'results/phase3g/failure-ledger-v1/summary.json').read_text())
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
   rows.append({'directory':directory,'status':'SOURCE_QUARANTINED' if mixed else 'PARTIAL_INTEGRITY_VERIFIED' if partial else 'PASS','recorded_git':head,'tracked_artifacts_reconstructed':True,'original_completion_seal_present':not partial,'mixed_unused_source':mixed,'scientific_disposition':quarantine['disposition'] if mixed else 'Original source integrity verified; scientific/numeric status separate.'})
  except Exception as exc:rows.append({'directory':directory,'status':'FAIL','error':repr(exc)})
  write(ROOT/(a.output+'.progress.json'),{'completed':len(rows),'runs':rows})
 BATCH.close()
 accepted={'PASS','PARTIAL_INTEGRITY_VERIFIED','NO_ORIGINAL_PROVENANCE_FORENSIC_ONLY','SOURCE_QUARANTINED'}
 write(ROOT/a.output,{'status':('PASS_WITH_QUARANTINE' if any(r['status']=='SOURCE_QUARANTINED' for r in rows) else 'PASS') if all(r['status'] in accepted for r in rows) else 'FAIL','runs':rows,
  'audit_source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'audit_script_sha256':sha(Path(__file__)),'engine':'persistent git batch-check plus content SHA256, cached by immutable object ID','scope':'Integrity/source verification only; does not turn failed science/numerics into success. Original provenance/seals retained.'})
 print(json.dumps(rows));assert all(r['status'] in accepted for r in rows)
if __name__=='__main__':main()
