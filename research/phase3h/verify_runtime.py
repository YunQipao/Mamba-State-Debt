"""Run on the accepted Linux environment after workers finish; no GPU allocation."""
import argparse,json,hashlib,importlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();expected={};runs=[]
 for path in sorted((ROOT/'results/phase3h').rglob('provenance.json')):
  if 'initial-layout-' in str(path):continue
  rec=json.loads(path.read_text());runs.append(str(path.parent.relative_to(ROOT)))
  for name,m in rec['executing_modules'].items():expected.setdefault(name,set()).add(m['sha256'])
 actual={};fail=[]
 for name,hashes in expected.items():
  module=importlib.import_module(name);h=sha(module.__file__);actual[name]={'sha256':h,'recorded_unique_hashes':sorted(hashes),'file_name':Path(module.__file__).name}
  if hashes!={h}:fail.append(name)
 result={'status':'PASS' if not fail else 'FAIL','runs':runs,'executing_modules':actual,'failures':fail,'audit_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'audit_source_sha256':sha(__file__),'scope':'Current loaded Linux module file hashes agree with all recorded H executions. No CUDA allocation, no new numerical run; original captured bindings/source/model hashes remain their own evidence.'};out=ROOT/a.output;assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'modules':len(actual),'runs':len(runs)},indent=2));assert not fail
if __name__=='__main__':main()
