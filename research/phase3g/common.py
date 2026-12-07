"""New G protocol identity; inherit accepted inference implementations, never F config."""
import sys,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('f_inheritance',ROOT/'research/phase3f/common.py');_f=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_f)
for _name in ('torch','nn','copy','gc','time','load_model','orders','physical_selection','stats','unique_bytes','assert_close','errors','TOL','Guard','write','seal','sha','capture','setup','CAL'):
 if hasattr(_f,_name):globals()[_name]=getattr(_f,_name)
import gc,time,copy
sys.path.insert(0,str(ROOT/'research/phase3g'))
def rows(path):return [json.loads(x) for x in (ROOT/path).read_text().splitlines()]
def init(output,extra=(),cuda=True,spec=None):
 cfg=json.loads((ROOT/'research/phase3g/config.json').read_text());assert cfg['model']=='mamba2-130m','First G protocol is130M only; new model requires a new frozen protocol'
 if cuda:setup(cfg,cfg['model'])
 out=ROOT/output;out.mkdir(parents=True,exist_ok=False)
 files=['research/phase3g/config.json','research/phase3g/PROTOCOL.md',CAL[cfg['model']]]+[str(p.relative_to(ROOT)) for stage in ('phase3d','phase3e','phase3f','phase3g') for p in (ROOT/'research'/stage).glob('*.py')]+list(extra)
 write(out/'provenance.json',capture({**cfg,**(spec or {}),'command':sys.argv},files,models=[cfg['model']] if cuda else ['gpt-neox-20b'],cuda=cuda));return cfg,out
