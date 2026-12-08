"""I original Git/source/seal verification, with explicit ended-partial ledger."""
import argparse,hashlib,json,sys,subprocess,importlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'research/phase3g'))
import importlib.util
_spec=importlib.util.spec_from_file_location('g_evidence_git_helpers',ROOT/'research/phase3g/verify_evidence.py');gverify=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(gverify)
# This file is executed as __main__, so the imported module is G's GitBatch helper.
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();base=ROOT/'results/phase3i';ledger={};results=[];cache={}
 for lp in sorted(base.glob('failure-ledger-v*/ledger.json')):
  lr=json.loads(lp.read_text());ls=json.loads((lp.parent/'seal.json').read_text())['files']
  for path,metric in ls.items():assert (sha(lp.parent/path),(lp.parent/path).stat().st_size)==(metric['sha256'],metric['bytes'])
  if 'audit_source_path' in lr:assert gverify.manifest(lr['audit_git'],lr['audit_source_path'])[0]==lr['audit_source_sha256']
  for name,value in lr['files'].items():
   assert name not in ledger or ledger[name]==value,'Conflicting forensic hash: '+name
   ledger[name]=value
 for directory in sorted(base.rglob('provenance.json')):
  parent=directory.parent
  if 'sync' in parent.parts:continue
  relative=str(parent.relative_to(ROOT));record=json.loads(directory.read_text());errors=[]
  try:
   assert record['schema']==2 and record['critical_source_clean'];head=record['git_commit'];assert len(head)==40
   assert hashlib.sha256(json.dumps(record['config'],sort_keys=True).encode()).hexdigest()==record['config_sha256']
   for path,h in record['critical_file_sha256'].items():assert gverify.manifest(head,path)[0]==h,path
   for path,m in record['artifact_sha256'].items():
    gitvalue=gverify.manifest(head,path)
    if gitvalue is not None:actual,size=gitvalue
    else:
     if path not in cache:
      target=ROOT/path
      # Invalid initial data was captured in its original checkout, later preserved separately.
      if not target.exists() and '/initial-layout-' in relative:
       alt=parent
       suffix=path.partition('results/phase3i/')[2];preserved=base/'initial-layout-phase3h-wave1'/suffix
       if preserved.exists():target=preserved
      assert target.is_file(),path;cache[path]=(sha(target),target.stat().st_size)
     actual,size=cache[path]
    assert (actual,size)==(m['sha256'],m['bytes']),path
   if (parent/'seal.json').exists():
    seal=json.loads((parent/'seal.json').read_text())['files'];actual={str(p.relative_to(parent)) for p in parent.rglob('*') if p.is_file() and p.name!='seal.json'};assert set(seal)==actual
    for path,m in seal.items():assert (sha(parent/path),(parent/path).stat().st_size)==(m['sha256'],m['bytes'])
    status='INVALID_INITIAL_DATA_INTEGRITY_ONLY' if '/initial-layout-' in relative else 'PASS'
   else:
    for path in parent.rglob('*'):
     if path.is_file():rpath=str(path.relative_to(ROOT));assert rpath in ledger;assert (sha(path),path.stat().st_size)==(ledger[rpath]['sha256'],ledger[rpath]['bytes'])
    status='INVALID_INITIALIZATION_FORENSIC_ONLY' if '/initial-layout-' in relative else 'PARTIAL_INTEGRITY_VERIFIED'
   if record['cuda_metadata_queried']:
    assert record['precision_profile']=='fp64_cumsum';assert all(v['module']=='ssd_precision_cuda' for v in record['active_combined_forward_bindings'].values())
   results.append({'directory':relative,'status':status,'git_commit':head,'config_sha256':record['config_sha256'],'completion_seal':(parent/'seal.json').exists()})
  except Exception as exc:results.append({'directory':relative,'status':'FAIL','error':repr(exc)})
 gverify.BATCH.close();report={'status':('PASS' if all(r['status']=='PASS' for r in results) else 'PASS_WITH_RETAINED_PARTIALS') if all(r['status']!='FAIL' for r in results) else 'FAIL','runs':results,'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'audit_source_sha256':sha(__file__),'scope':'Original Git artifacts reconstructed; current private inputs/seals checked; no rewriting originals or turning numerical failures into passes. Executing module byte hashes remain captured per-run; this auditor does not certify cross-library replacement compatibility.'};dest=ROOT/a.output;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'runs':len(results),'failures':[r for r in results if r['status']=='FAIL']},indent=2));assert report['status']!='FAIL'
if __name__=='__main__':main()
