"""Explicit current I scope plus previous H verified evidence; exclude mutable environment caches."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return {'sha256':h.hexdigest(),'bytes':p.stat().st_size}
def paths():
 selected=set(subprocess.check_output(['git','-C',str(ROOT),'ls-files'],text=True).splitlines());old=ROOT/'results/phase3h/sync/work-v1.json'
 if old.exists():selected.update(json.loads(old.read_text())['files'])
 for top in ('results/phase3i','assets/phase3i/sources'):
  selected.update(str(p.relative_to(ROOT)) for p in (ROOT/top).rglob('*') if p.is_file() and 'sync' not in p.relative_to(ROOT).parts and not p.name.startswith('._'))
 for p in (ROOT/'results/phase3i').rglob('provenance.json'):selected.update(json.loads(p.read_text())['artifact_sha256'])
 return sorted(p for p in selected if not p.startswith('results/phase3i/sync/') and not Path(p).name.startswith('._'))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--paths-from');a=p.parse_args();selected=json.loads(Path(a.paths_from).read_text())['files'] if a.paths_from else paths();files={};missing=[]
 for name in sorted(selected):
  p=ROOT/name
  if p.is_file():files[name]=digest(p)
  else:missing.append(name)
 out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();out.write_text(json.dumps({'head':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'files':files,'missing':missing,'scope':'Current tracked sources/docs; all I raw, failures and logs; I reference snapshots; original per-run artifacts including weights; previous H verified scope. Environment/compiler/HF caches, Git internals/worktrees and I sync self-references excluded. All prior data retained.'},indent=2)+'\n');print(json.dumps({'files':len(files),'bytes':sum(v['bytes'] for v in files.values()),'missing':missing}));assert not missing
if __name__=='__main__':main()
