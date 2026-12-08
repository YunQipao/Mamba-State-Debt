"""Explicit private delivery scope; no symlinked environment/compiler caches or self-reference."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PREFIX='results/private/evidence-driven-redesign/sync/'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return {'sha256':h.hexdigest(),'bytes':p.stat().st_size}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--paths-from');a=p.parse_args()
 if a.paths_from:paths=json.loads(Path(a.paths_from).read_text())['files']
 else:
  paths=set(subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines());old=ROOT/'results/phase3i/sync/work-v1.json';paths.update(json.loads(old.read_text())['files'])
  for top in ['results/private/evidence-driven-redesign','assets/evidence-driven-redesign','results/private/closeout-and-pivot','results/private/phase3i-publication']:
   paths.update(str(p.relative_to(ROOT)) for p in (ROOT/top).rglob('*') if p.is_file() and not p.name.startswith('._'))
  for r in (ROOT/'results/private/evidence-driven-redesign').rglob('provenance.json'):paths.update(json.loads(r.read_text())['artifact_sha256'])
  c=json.loads((ROOT/'results/private/evidence-driven-redesign/historical-curves-v1.json').read_text());paths.update(c['input_sha256']);paths.update(r['path'] for r in json.loads((ROOT/'results/private/evidence-driven-redesign/historical-initial-values.json').read_text()))
 files={};missing=[]
 for n in sorted(paths):
  if n.startswith(PREFIX) or Path(n).name.startswith('._'):continue
  if (ROOT/n).is_file():files[n]=digest(ROOT/n)
  else:missing.append(n)
 out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();out.write_text(json.dumps({'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'files':files,'missing':missing,'scope':'All current tracked files, prior verified I scope, new raw/source snapshots, closeout private pending artifacts, repaired publication receipts, used input artifacts and historical curve sources. Git internals/worktrees/env/compiler caches, metadata sidecars and self-referential sync receipts excluded.'},indent=2)+'\n');print(json.dumps({'files':len(files),'bytes':sum(v['bytes'] for v in files.values()),'missing':missing}));assert not missing
if __name__=='__main__':main()
