"""New G protocol identity; inherit accepted inference implementations, never F config."""
import sys,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('f_inheritance',ROOT/'research/phase3f/common.py');_f=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_f)
for _name in ('torch','nn','copy','gc','time','load_model','orders','physical_selection','stats','unique_bytes','assert_close','errors','TOL','Guard','write','seal','sha','capture','setup','CAL'):
 if hasattr(_f,_name):globals()[_name]=getattr(_f,_name)
import gc,time,copy,hashlib,subprocess
sys.path.insert(0,str(ROOT/'research/phase3g'))
def rows(path):return [json.loads(x) for x in (ROOT/path).read_text().splitlines()]
def frozen_config(cfg):
 expected={'model':'mamba2-130m','precision':'float32','device':'cuda','seed':1207093,'primary_rank':96,'primary_gap':128,'prefix':128,'post':128,'confirmation_documents':64,'memory_confirmation_families':128,'bootstrap':10000,'delta_nll':.1,'recall_margin':.05,'minimum_effect':.02,'data':'results/phase3g/data-v2'}
 assert all(cfg[k]==v for k,v in expected.items()),'Frozen G runtime/data identity changed; create a new prospective protocol and runner, do not relabel130M FP32 fixed loops'
 assert 0<cfg['budget_seconds']<=36000,'G budget exceeds10h'
 return cfg

def init(output,extra=(),cuda=True,spec=None):
 cfg=frozen_config(json.loads((ROOT/'research/phase3g/config.json').read_text()))
 if cuda:setup(cfg,cfg['model'])
 out=ROOT/output;out.mkdir(parents=True,exist_ok=False)
 files=['research/phase3g/config.json','research/phase3g/PROTOCOL.md',CAL[cfg['model']]]+[str(p.relative_to(ROOT)) for stage in ('phase3d','phase3e','phase3f','phase3g') for p in (ROOT/'research'/stage).glob('*.py')]+list(extra)
 record=capture({**cfg,**(spec or {}),'command':sys.argv},files,models=[cfg['model']] if cuda else ['gpt-neox-20b'],cuda=cuda)
 for path,m in record['artifact_sha256'].items():
  if path.startswith('research/'):
   blob=subprocess.run(['git','-C',str(ROOT),'show',record['git_commit']+':'+path],capture_output=True)
   assert blob.returncode==0 and hashlib.sha256(blob.stdout).hexdigest()==m['sha256'],'Research source snapshot changed during capture: '+path
 assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==record['git_commit'],'Git HEAD changed during capture; stop before model execution'
 write(out/'provenance.json',record);return cfg,out
