"""Fail-closed verification of prospective schema2 Git/artifact/result evidence."""
import argparse,hashlib,importlib,json,subprocess
from pathlib import Path
from review_audit_metadata import execution_metadata
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('directories',nargs='+');p.add_argument('--output',required=True);a=p.parse_args();reports=[];cache={}
for name in a.directories:
 directory=ROOT/name;errors=[];warnings=[]
 try:
  record=json.loads((directory/'provenance.json').read_text());assert record['schema']==2;head=record['git_commit'];assert len(head)==40
  assert hashlib.sha256(json.dumps(record['config'],sort_keys=True).encode()).hexdigest()==record['config_sha256']
  for file,h in record['critical_file_sha256'].items():
   blob=subprocess.check_output(['git','-C',str(ROOT),'show',head+':'+file]);assert hashlib.sha256(blob).hexdigest()==h,file
  for file,m in record['artifact_sha256'].items():
   if file in record['critical_file_sha256']:
    assert m['sha256']==record['critical_file_sha256'][file],file
    continue # Reconstruct tracked config from the recorded commit, not a later checkout.
   if file not in cache:cache[file]=sha(ROOT/file)
   assert cache[file]==m['sha256'],file
  for name,m in record['executing_modules'].items():
   key='module:'+name
   if key not in cache:cache[key]=sha(Path(importlib.import_module(name).__file__))
   assert cache[key]==m['sha256'],key
  seal=json.loads((directory/'seal.json').read_text());assert seal['files'];assert {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file() and p.name!='seal.json'}==set(seal['files'])
  for file,m in seal['files'].items():assert sha(directory/file)==m['sha256'],file
  if (directory/'summary.json').exists():
   summary=json.loads((directory/'summary.json').read_text())
   for file,h in summary.get('output_files',{}).items():assert sha(ROOT/file)==h,file
  if 'execution_options' in record:
   assert record['execution_options']['resume_requested']==('--resume' in record['command'])==record['config']['resume']
   assert hashlib.sha256(json.dumps({k:v for k,v in record['config'].items() if k!='resume'},sort_keys=True).encode()).hexdigest()==record['protocol_sha256']
  bindings=record.get('active_combined_forward_bindings',{})
  effective='fp64_cumsum' if bindings and all(v['module']=='ssd_precision_cuda' for v in bindings.values()) else None
  if effective and record.get('precision_profile')!=effective:warnings.append({'kind':'ORIGINAL_PROFILE_LABEL_MISMATCH','raw_field':record.get('precision_profile'),'effective_verified_from_original_bindings':effective,'handling':'Original retained; source/input/library/seal verified, not a claim that the original label was correct.'})
  for attempt_path in directory.glob('attempt-provenance-*.json'):
   attempt=json.loads(attempt_path.read_text())
   for field in ['git_commit','critical_file_sha256','artifact_sha256','executing_modules','distribution_versions','torch_loaded_version','triton_loaded_version','cuda_runtime','cuda_device','precision_profile','active_combined_forward_bindings','protocol_sha256']:assert attempt.get(field)==record.get(field),field+' changed across attempts'
   assert attempt['execution_options']['resume_requested']==('--resume' in attempt['command'])==attempt['config']['resume']
   assert hashlib.sha256(json.dumps(attempt['config'],sort_keys=True).encode()).hexdigest()==attempt['config_sha256']
   assert hashlib.sha256(json.dumps({k:v for k,v in attempt['config'].items() if k!='resume'},sort_keys=True).encode()).hexdigest()==attempt['protocol_sha256']
  assert record['critical_source_clean'] is True
  status='PASS'
 except Exception as exc:errors.append(repr(exc));status='FAIL'
 reports.append({'directory':str(directory.relative_to(ROOT)),'status':status,'errors':errors,'metadata_warnings':warnings})
out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'status':'PASS' if all(r['status']=='PASS' for r in reports) else 'FAIL','runs':reports,'audit_execution':execution_metadata(__file__)},indent=2)+'\n');print(out.read_text());raise SystemExit(0 if all(r['status']=='PASS' for r in reports) else 1)
