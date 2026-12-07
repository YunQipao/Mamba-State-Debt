"""Forensic accounting only; never synthesizes original run provenance or seals."""
import argparse,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;out.mkdir(exist_ok=False);raw=ROOT/'results/phase3f';partial=[];files={}
 for directory in sorted(raw.iterdir()):
  if not directory.is_dir() or directory==out or directory.name.startswith(('queue-','control-','completion-','sync')):continue
  if (directory/'seal.json').exists() or not (directory/'provenance.json').exists():continue
  partial.append({'directory':str(directory.relative_to(ROOT)),'original_provenance_present':True,'original_completion_seal_present':False})
  for f in directory.rglob('*'):
   if f.is_file():files[str(f.relative_to(ROOT))]={'sha256':sha(f),'bytes':f.stat().st_size}
 summary={'status':'FORENSIC_ONLY','partial_runs':partial,'files':files,'scope':'Integrity inventory only, not original execution identity or completion. Original partials immutable; no original seal synthesized.'};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'seal.json').write_text(json.dumps({'files':{'summary.json':{'sha256':sha(out/'summary.json'),'bytes':(out/'summary.json').stat().st_size}}},indent=2)+'\n');print(len(partial))
if __name__=='__main__':main()
