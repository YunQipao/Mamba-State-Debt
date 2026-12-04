"""Verify exported bytes and mapped public source; not GPU/environment verification."""
import gzip,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
manifest=json.loads((ROOT/'docs/phase3c/evidence-manifest.json').read_text())
mapping=json.loads((ROOT/'docs/phase3c/source-map.json').read_text())['private_to_public']
known={'docs/CODE_AUDIT.md','docs/inherited/M1_ACCEPTANCE_VALIDATION.md','docs/inherited/M1_INCREMENTAL_DECODE.md'}
checked=[];sanitized=[];cache={}
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(commit,path):
 key=(commit,path)
 if key not in cache:cache[key]=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+path])
 return cache[key]
for record in manifest['files']:
 p=ROOT/record['path'];data=p.read_bytes();assert sha(data)==record['gzip_sha256'],str(p)
 raw=gzip.decompress(data);assert sha(raw)==record['original_sha256'],str(p)
 if p.name=='provenance.json.gz':
  r=json.loads(raw);public=mapping[r['git_commit']]
  assert sha(json.dumps(r['config'],sort_keys=True).encode())==r['config_sha256']
  for name,h in r['critical_file_sha256'].items():
   actual=sha(blob(public,name))
   if actual!=h:
    assert name in known,name
    sanitized.append({'source_commit':r['git_commit'],'file':name,'original_sha256':h,'public_sha256':actual})
  for name,item in r['artifact_sha256'].items():
   if name.startswith(('research/','research-redesign/')):
    assert sha(blob(public,name))==item['sha256'],name
 checked.append(record['path'])
print(json.dumps({'status':'PASS','files':len(checked),'unique_sanitized_document_exceptions':list({json.dumps(x,sort_keys=True):x for x in sanitized}.values()),
 'scope':'Exact gzip/original byte hashes and mapped tracked source verified. Only three pre-existing sanitized documentation files may differ; no executable exception. Does not load models, re-run CUDA, verify installed binaries, or assert all private archive files are published.'},indent=2))
