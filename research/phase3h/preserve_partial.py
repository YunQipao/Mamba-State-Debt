"""Integrity-only companion for ended failed attempts; no original seal or success is added."""
import argparse,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def digest(p):return {'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('directories',nargs='+');a=p.parse_args();out=ROOT/a.output;assert not out.exists();files={}
 for name in a.directories:
  source=ROOT/name;assert source.is_dir() and not (source/'seal.json').exists(),'Only reviewed ended partials, never completed originals'
  files.update({str(x.relative_to(ROOT)):digest(x) for x in source.rglob('*') if x.is_file()})
 assert files;out.mkdir(parents=True);(out/'ledger.json').write_text(json.dumps({'files':files,'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'audit_source_path':str(Path(__file__).relative_to(ROOT)),'audit_source_sha256':digest(Path(__file__))['sha256'],'scope':'Reviewed ended partial integrity only. Original missing completion seal and software/numeric failure remain unchanged; no scientific success claimed.'},indent=2)+'\n');(out/'seal.json').write_text(json.dumps({'files':{'ledger.json':digest(out/'ledger.json')}},indent=2)+'\n');print(json.dumps({'files':len(files),'output':a.output}))
if __name__=='__main__':main()
