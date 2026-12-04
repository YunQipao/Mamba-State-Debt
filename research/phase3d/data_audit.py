"""Broader exact historical JSONL audit, in addition to prospective cohort seals."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from review_provenance import capture,write,seal
out=ROOT/'results/phase3d/data-audit-v1';out.mkdir(exist_ok=False);limit=64*1024*1024
files=[];skipped=[]
for directory in ('assets','results','history'):
 for p in (ROOT/directory).rglob('*.jsonl'):
  if 'phase3d' in p.parts or p.name.startswith('._'):continue
  if p.stat().st_size>limit:skipped.append(str(p.relative_to(ROOT)));continue
  files.append(p)
new=[ROOT/'results/phase3d/data-v1'/f'{r}.jsonl' for r in ('train','calibration','discovery','validation','test')]
write(out/'provenance.json',capture({'max_historical_file_bytes':limit,'skipped':skipped},
 ['research/phase3d/data_audit.py',*[str(p.relative_to(ROOT)) for p in files+new]],cuda=False))
docs={};prefixes={};bad_lines=[]
def token_hash(t):return hashlib.sha256(json.dumps(t,separators=(',',':')).encode()).hexdigest()
for p in files:
 for number,line in enumerate(p.read_text().splitlines()):
  try:r=json.loads(line)
  except Exception as exc:bad_lines.append({'path':str(p.relative_to(ROOT)),'line':number,'error':repr(exc)});continue
  if not isinstance(r,dict):continue
  h=r.get('document_sha256')
  if isinstance(h,str):docs.setdefault(h,set()).add(str(p.relative_to(ROOT)))
  t=r.get('tokens')
  if isinstance(t,list) and len(t)>=257 and all(isinstance(x,int) for x in t[:257]):prefixes.setdefault(token_hash(t[:257]),set()).add(str(p.relative_to(ROOT)))
conflicts=[];roles={};seen={}
for p in new:
 role=p.stem;rows=[json.loads(s) for s in p.read_text().splitlines()];roles[role]={'rows':len(rows),'documents':len({r['document_sha256'] for r in rows})}
 for r in rows:
  matches=docs.get(r['document_sha256'],set())|prefixes.get(token_hash(r['tokens'][:257]),set())
  if matches:conflicts.append({'role':role,'id':r['id'],'historical_files':sorted(matches)})
  key=r['document_sha256'];seen.setdefault(key,set()).add(role)
cross_roles={h:sorted(s) for h,s in seen.items() if len(s)>1}
write(out/'summary.json',{'status':'PASS' if not conflicts and not cross_roles and not bad_lines else 'FAIL','roles':roles,
 'scanned_historical_files':len(files),'unique_historical_document_hashes':len(docs),'unique_historical_257_prefix_hashes':len(prefixes),
 'historical_conflicts':conflicts,'cross_role_conflicts':cross_roles,'bad_lines':bad_lines,'skipped_large_files':skipped,
 'scope':'Exact normalized document fingerprints and first257 token prefixes in available historical JSONL<=64MiB. Not near-duplicate, arbitrary substring, external-data or pretraining-contamination proof.'});seal(out);print((out/'summary.json').read_text());assert not conflicts and not cross_roles and not bad_lines
