"""Verify byte-exact exports, original seal/partial bindings and public source mappings."""
import gzip,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(b):return hashlib.sha256(b).hexdigest()
manifest=json.loads((ROOT/'docs/phase3d/evidence-manifest.json').read_text());mapping=json.loads((ROOT/'docs/phase3d/source-map.json').read_text())['private_to_public']
known={'docs/CODE_AUDIT.md','docs/inherited/M1_ACCEPTANCE_VALIDATION.md','docs/inherited/M1_INCREMENTAL_DECODE.md'}
cache={};exports={};warnings=[];provenance_count=0
batch=subprocess.Popen(['git','-C',str(ROOT),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def blob(commit,path):
 key=(commit,path)
 if key not in cache:
  batch.stdin.write((commit+':'+path+'\n').encode());batch.stdin.flush();header=batch.stdout.readline().decode().split();assert len(header)==3 and header[1]=='blob',(commit,path,header)
  size=int(header[2]);data=batch.stdout.read(size);assert len(data)==size and batch.stdout.read(1)==b'\n';cache[key]=data
 return cache[key]
for item in manifest['files']:
 data=(ROOT/item['path']).read_bytes();assert sha(data)==item['gzip_sha256'],item['path'];raw=gzip.decompress(data)
 assert sha(raw)==item['original_sha256'] and len(raw)==item['original_bytes'],item['path'];exports[item['private_path']]=raw
ledger=json.loads(exports['results/phase3d/failure-ledger-v1/summary.json'])
for item in manifest['files']:
 path=item['private_path'];parent=str(Path(path).parent);name=Path(path).name
 if 'original_completion_seal_present' in item:
  if item['original_completion_seal_present'] and name!='seal.json':
   seal=json.loads(exports[parent+'/seal.json']);assert seal['files'][name]['sha256']==item['original_sha256'],path
  elif not item['original_completion_seal_present']:
   assert ledger['files'][path]['sha256']==item['original_sha256'],path
 if name=='provenance.json':
  record=json.loads(exports[path]);public=mapping[record['git_commit']];provenance_count+=1
  assert record['schema']==2 and record['critical_source_clean'] is True
  assert sha(json.dumps(record['config'],sort_keys=True).encode())==record['config_sha256'],path
  for file,h in record['critical_file_sha256'].items():
   actual=sha(blob(public,file))
   if actual!=h:
    assert file in known,'Unexpected critical source difference: '+file
    warnings.append({'file':file,'original_sha256':h,'public_sha256':actual})
  for file,m in record['artifact_sha256'].items():
   if file.startswith(('research/','research-redesign/')):assert sha(blob(public,file))==m['sha256'],file
closing=json.loads(exports['results/phase3d/config-routing-audit.json'])
assert sha(blob(mapping[closing['source_git']],'research/phase3d/check_configuration.py'))==closing['source_sha256']
batch.stdin.close();batch.wait()
assert sha((ROOT/'research/phase3d/export_public.py').read_bytes())==manifest['exporter_sha256']
report={'status':'PASS','exact_exported_files':len(manifest['files']),'original_provenance_checked':provenance_count,
 'known_sanitized_document_exceptions':list({json.dumps(x,sort_keys=True):x for x in warnings}.values()),
 'scope':'Exact compressed/original bytes, original complete seals or post-exit partial ledger, recorded config hashes and mapped source checked. Only three inherited sanitized documents differ; no executable exception. Does not publish inputs/checkpoints, rerun CUDA, independently verify installed binaries or turn failed gates into success.'}
print(json.dumps(report,indent=2))
