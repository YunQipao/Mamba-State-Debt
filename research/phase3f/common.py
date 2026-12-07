"""Phase3F uses accepted static Native paths; its own immutable protocol/provenance."""
import sys,copy,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/phase3e'),str(ROOT/'research/phase3d'),str(ROOT/'src'),str(ROOT/'scripts')]
# Avoid ambiguous common-module recursion; explicit load of E helpers.
import importlib.util
_spec=importlib.util.spec_from_file_location('phase3e_helpers',ROOT/'research/phase3e/common.py');_e=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_e)
for _name in ('torch','nn','load_model','orders','physical_selection','stats','unique_bytes','assert_close','errors','TOL','Guard','write','seal','sha','capture','setup','CAL'):globals()[_name]=getattr(_e,_name)
def rows(path):return [json.loads(s) for s in (ROOT/path).read_text().splitlines()]
def init(output,extra=(),cuda=True,spec=None):
 cfg=json.loads((ROOT/'research/phase3f/config.json').read_text())
 assert cfg['model']=='mamba2-130m','F runtime is accepted only for130M; do not relabel default130M loads as another model'
 assert (cfg['batch'],cfg['length'],cfg['steps'],cfg['rank'],cfg['alpha'],cfg['seed'])==(4,256,256,8,16,1072031),'Frozen F training/config contract changed; make a new prospective protocol and runner, not misleading metadata'
 if cuda:setup(cfg,cfg['model'])
 out=ROOT/output;out.mkdir(parents=True,exist_ok=False)
 files=['research/phase3f/config.json','research/phase3f/PROTOCOL.md',CAL[cfg['model']]]
 files += [str(p.relative_to(ROOT)) for top in ('phase3d','phase3e','phase3f') for p in (ROOT/'research'/top).glob('*.py')]
 files += list(extra)
 write(out/'provenance.json',capture({**cfg,**(spec or {}),'command':sys.argv},files,models=[cfg['model']] if cuda else ['gpt-neox-20b'],cuda=cuda))
 return cfg,out
def selection(name):
 m=json.loads((ROOT/'results/phase3e/mappings-v2/mappings.json').read_text());name='gradient_legacy_anchor' if name=='anchor' else name
 return {i:list(range(24)) for i in range(24)} if name=='full' else {int(k):v for k,v in m[name]['selection'].items()}
def candidate(master,name):return copy.deepcopy(master) if name=='full' else physical_selection(master,selection(name))
# Historical helper modules prepend their own search paths. Restore THIS stage
# first so `quality` resolves F's gated loader, never E's unrelated CLI module.
sys.path.insert(0,str(ROOT/'research/phase3f'))
