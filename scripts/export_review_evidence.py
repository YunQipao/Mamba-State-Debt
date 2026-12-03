"""Export immutable review evidence without private stdout/weights/data or 28k row files."""
import argparse,gzip,hashlib,json,shutil
from pathlib import Path
from review_audit_metadata import execution_metadata
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',default='results/public/review');p.add_argument('--private-literal',action='append',default=[]);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);private=ROOT/'results/private';inventory=[]
run_names=['review-forward-v1','review-gradient-v1','review-gradient-v2','review-gradient-v3','review-model-v1','recall-generation-validation-v1','recall-data-validation-v1','recall-validation-130-v2','recall-validation-370-v2','recall-generation-test-v1','recall-data-test-v1','calibration-review-130-v1','calibration-review-370-v1','calibration-historical16-v1','recall-test-130-v1','recall-test-370-v1']
def safe_copy(src,dst):
 data=src.read_bytes()
 for literal in a.private_literal:
  if literal.encode() in data:raise RuntimeError('Private literal in export candidate '+str(src.relative_to(ROOT)))
 dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
for name in run_names:
 source=private/name
 if not source.exists():continue
 dest=out/'runs'/name;files=[]
 for path in sorted(source.iterdir()):
  if not path.is_file() or path.suffix!='.json':continue
  safe_copy(path,dest/path.name);files.append(path.name)
 raw=source/'raw.jsonl'
 if raw.exists():
  data=raw.read_bytes()
  for literal in a.private_literal:
   if literal.encode() in data:raise RuntimeError('Private literal in raw records')
  dest.mkdir(parents=True,exist_ok=True)
  with (dest/'raw.jsonl.gz').open('wb') as f:
   with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(data)
  (dest/'raw-identity.json').write_text(json.dumps({'uncompressed_raw_sha256':hashlib.sha256(data).hexdigest(),'rows':len(data.splitlines()),'compressed_sha256':hashlib.sha256((dest/'raw.jsonl.gz').read_bytes()).hexdigest(),'note':'Original JSONL bytes, gzip only. Atomic row journals retained privately; original seal also exported. Accepted evidence is not redacted or rewritten.'},indent=2)+'\n');files+=['raw.jsonl.gz','raw-identity.json']
 inventory.append({'run':name,'files':files,'complete_seal':(source/'seal.json').exists(),'partial_evidence_must_not_be_counted_as_pass':not (source/'seal.json').exists()})
for name in ['review-initial-evidence-verification.json','review-pretest-verification.json','review-final-provenance-verification.json','recall-final-audit.json','review-observer-manifest.json']:
 path=private/name
 if path.exists():safe_copy(path,out/name)
for name in ['review-validation-controller-v1','recall-test-controller-v1','recall-test-controller-v2']:
 path=private/name/'events.json'
 if path.exists():safe_copy(path,out/'controllers'/(name+'.json'))
data=ROOT/'assets/recall_review_v1'
for name in ['calibration-manifest.json','validation-manifest.json','test-manifest.json','selection.json']:
 safe_copy(data/name,out/'data'/name)
for name in ['review_gpu_telemetry.jsonl']:
 path=private/name
 if path.exists():safe_copy(path,out/name)
(out/'export_execution.json').write_text(json.dumps(execution_metadata(__file__,private_literal_rules=len(a.private_literal)),indent=2)+'\n')
(out/'export_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n');print('exported',len(inventory),'review runs; immutable JSON/gzip data, no private logs or weights')
