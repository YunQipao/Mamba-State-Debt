"""Phase I immutable identity, inheriting accepted H FP32 runtime unchanged."""
import sys,importlib.util,json,hashlib,subprocess,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'research/phase3h'))
from hcommon import torch,nn,copy,gc,load_model,orders,physical_selection,stats,unique_bytes,TOL,Guard,write,seal,sha,capture,setup,CAL,compare
sys.path.insert(0,str(HERE))
CFG={'phase':'3I','seed':1208109,'precision':'float32','device':'cuda','budget_seconds':21600,'data':'results/phase3i/data-v1','prefix':128,'gap':128,'post':128,'bootstrap':10000,'minimum_effect':.02,'match_discovery':.025,'match_confirmation':.05,'documents130':160,'documents370':80}
def rows(path):return [json.loads(x) for x in (ROOT/path).read_text().splitlines()]
def init(output,extra=(),cuda=True,model='mamba2-130m',spec=None):
 cfg={**CFG,'model':model,**(spec or {})}
 for p in (*extra,CAL[model]):assert (ROOT/p).is_file(),p
 if cuda:setup(cfg,model)
 out=ROOT/output;out.mkdir(parents=True,exist_ok=False)
 files=[CAL[model]]+[str(p.relative_to(ROOT)) for phase in ('phase3d','phase3e','phase3f','phase3g','phase3h','phase3i') for p in (ROOT/'research'/phase).glob('*') if p.is_file() and p.suffix in ('.py','.json','.md')]+list(extra)
 record=capture({**cfg,'command':sys.argv},files,models=[model] if cuda else ['gpt-neox-20b'],cuda=cuda)
 for p,v in record['artifact_sha256'].items():
  if p.startswith('research/'):assert hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',record['git_commit']+':'+p])).hexdigest()==v['sha256'],p
 assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==record['git_commit'];write(out/'provenance.json',record);return cfg,out
def finish(out,summary):
 r=json.loads((out/'provenance.json').read_text());assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==r['git_commit']
 for p,v in r['artifact_sha256'].items():
  if p.startswith('research/'):assert sha(ROOT/p)==v['sha256'],p
 if r['cuda_metadata_queried']:summary.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
 write(out/'summary.json',summary);seal(out)
