"""Freeze existing incomplete executions without repairing their original seals."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RAW=ROOT/'results/phase3g'
def main():
 out=RAW/'failure-ledger-v1';assert not out.exists();out.mkdir();partial=[p for p in RAW.iterdir() if p.is_dir() and not (p/'seal.json').exists() and (p/'provenance.json').exists()];files={str(f.relative_to(ROOT)):{'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size} for p in partial for f in p.rglob('*') if f.is_file()};result={'status':'PASS','source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'partial_runs':[{'directory':str(p.relative_to(ROOT)),'original_provenance_present':True,'original_completion_seal_present':False} for p in partial],'files':files,'scope':'Forensic inventory only. Original failures, source versions, partial outputs and missing completion seals are unchanged; no successful experiment inferred.'};(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(out/'seal.json').write_text(json.dumps({'files':{'summary.json':{'sha256':hashlib.sha256((out/'summary.json').read_bytes()).hexdigest(),'bytes':(out/'summary.json').stat().st_size}}},indent=2)+'\n');print('Partial source records frozen',len(partial))
if __name__=='__main__':main()
