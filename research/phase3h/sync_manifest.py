"""Hash explicit reproducibility scope without Git internals or derived environment caches."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return {'sha256':h.hexdigest(),'bytes':p.stat().st_size}
def paths():
 result=set(subprocess.check_output(['git','-C',str(ROOT),'ls-files'],text=True).splitlines())
 for top in ('results/phase3h','assets/phase3h/sources'):
  result.update(str(p.relative_to(ROOT)) for p in (ROOT/top).rglob('*') if p.is_file() and 'sync' not in p.relative_to(ROOT).parts and not p.name.startswith('._'))
 # Include the previous verified G synchronization scope, not every unrelated cached asset.
 for top in ('results/phase3g',):
  result.update(str(p.relative_to(ROOT)) for p in (ROOT/top).rglob('*') if p.is_file() and 'sync' not in p.relative_to(ROOT).parts and not p.name.startswith('._'))
 for record in (ROOT/'results/phase3h').rglob('provenance.json'):
  if 'initial-layout-' in str(record):continue
  r=json.loads(record.read_text())
  for name in r['artifact_sha256']:
   if (ROOT/name).is_file():result.add(name)
 result.add('assets/data/phase3f/wiki103-train0.parquet')
 return sorted(p for p in result if not p.startswith('results/phase3h/sync/') and not Path(p).name.startswith('._'))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--paths-from');a=p.parse_args();selected=json.loads(Path(a.paths_from).read_text())['files'].keys() if a.paths_from else paths();files={};missing=[]
 for name in sorted(selected):
  target=ROOT/name
  if target.is_file():files[name]=digest(target)
  else:missing.append(name)
 out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();out.write_text(json.dumps({'head':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'files':files,'missing':missing,'scope':'All current tracked files; all H raw including invalid/partials/logs; prior G raw; all existing per-run H artifact inputs plus used natural source and new reference sources. Git/env/compiler/HF caches, worktrees and self-referential sync receipts excluded. Prior unrelated phase data is preserved, not silently claimed audited by this scope.'},indent=2)+'\n');print(json.dumps({'files':len(files),'bytes':sum(v['bytes'] for v in files.values()),'missing':missing,'output':a.output}));assert not missing
if __name__=='__main__':main()
