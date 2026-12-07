"""H identity and immutable-source checks; G's accepted runtime is inherited unchanged."""
import sys,json,hashlib,subprocess,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/phase3g'))
from common import torch,nn,copy,gc,load_model,orders,physical_selection,stats,unique_bytes,TOL,Guard,write,seal,sha,capture,setup,CAL
from gate import compare
def rows(path):return [json.loads(s) for s in (ROOT/path).read_text().splitlines()]
CFG={'phase':'3H','seed':1207108,'precision':'float32','device':'cuda','budget_seconds':21600,'data':'results/phase3h/data-v2','prefix':128,'gap':128,'post':128,'documents':80,'static_families':512,'history_families':64,'bootstrap':10000,'delta_nll':.1,'recall_margin':.05,'minimum_effect':.02}
def init(output,extra=(),cuda=True,spec=None,model='mamba2-130m'):
 cfg={**CFG,'model':model,**(spec or {})}
 for required in (*extra,CAL[model]):assert (ROOT/required).is_file(),'Missing required private input: '+str(required)
 if cuda:setup(cfg,model)
 out=ROOT/output;out.mkdir(parents=True,exist_ok=False)
 files=['research/phase3h/PROTOCOL.md',CAL[model]]+[str(p.relative_to(ROOT)) for phase in ('phase3d','phase3e','phase3f','phase3g','phase3h') for p in (ROOT/'research'/phase).glob('*') if p.is_file() and p.suffix in ('.py','.json','.md')]+list(extra)
 record=capture({**cfg,'command':sys.argv},files,models=[model] if cuda else ['gpt-neox-20b'],cuda=cuda)
 for p,v in record['artifact_sha256'].items():
  if p.startswith('research/'):
   blob=subprocess.check_output(['git','-C',str(ROOT),'show',record['git_commit']+':'+p]);assert hashlib.sha256(blob).hexdigest()==v['sha256'],'Source capture mismatch '+p
 assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==record['git_commit']
 write(out/'provenance.json',record);return cfg,out
def finish(out,summary):
 record=json.loads((out/'provenance.json').read_text());assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==record['git_commit']
 for p,v in record['artifact_sha256'].items():
  if p.startswith('research/'):assert sha(ROOT/p)==v['sha256'],'Executing checkout changed '+p
 if record['cuda_metadata_queried']:
  summary.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
 write(out/'summary.json',summary);seal(out)
