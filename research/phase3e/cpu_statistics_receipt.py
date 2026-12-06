"""Run statistical positive/negative tests with a prospective CPU receipt."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from review_provenance import capture,write,seal
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
write(out/'provenance.json',capture({'command':sys.argv,'purpose':'Independent family/duplicate/tied-rank statistical contracts'},['research/phase3e/cpu_statistics_receipt.py','research/phase3e/analysis_core.py','tests/test_phase3e_statistics.py'],cuda=False))
r=subprocess.run([sys.executable,str(ROOT/'tests/test_phase3e_statistics.py')],capture_output=True,text=True);(out/'test.log').write_text(r.stdout+r.stderr);write(out/'summary.json',{'status':'PASS' if r.returncode==0 else 'FAIL','returncode':r.returncode,'runner':'Standalone exact test functions; pytest not required'});assert r.returncode==0;seal(out)
