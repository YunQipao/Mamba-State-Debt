"""Strict prospective provenance for the Phase 2 review; no retrospective repair."""
import hashlib,importlib,importlib.metadata as md,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],stderr=subprocess.PIPE)
def capture(config,files=(),models=(),cuda=True):
 head=git('rev-parse','HEAD').decode().strip();assert len(head)==40
 tracked=git('ls-files','-z').decode().split('\0');tracked=[p for p in tracked if p]
 critical=[p for p in tracked if p.startswith(('src/','tests/','scripts/','configs/','docs/'))]
 for directory in ['src','tests','scripts','configs']:
  actual={str(p.relative_to(ROOT)) for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in ['.py','.json','.txt'] and not p.name.startswith('._') and '__pycache__' not in p.parts}
  if actual-set(critical):raise RuntimeError('Untracked executable/config source: '+repr(sorted(actual-set(critical))))
 manifest={}
 for p in critical:
  expected=hashlib.sha256(git('show',head+':'+p)).hexdigest();actual=sha(ROOT/p)
  if actual!=expected:raise RuntimeError('Uncommitted critical source: '+p)
  manifest[p]=actual
 packages={}
 for name in ['torch','mamba-ssm','causal-conv1d','triton','pytorch-triton','transformers','datasets','numpy','einops','huggingface-hub']:
  try:packages[name]=md.version(name)
  except md.PackageNotFoundError:packages[name]=None
 modules={}
 for name in (['torch','triton','causal_conv1d_cuda','causal_conv1d.causal_conv1d_interface','mamba_ssm.modules.mamba2','mamba_ssm.ops.triton.ssd_combined','mamba_ssm.ops.triton.ssd_chunk_state','mamba_ssm.ops.triton.ssd_chunk_scan','mamba_ssm.ops.triton.ssd_state_passing','mamba_ssm.ops.triton.layernorm_gated'] if cuda else ['numpy','transformers','tokenizers','tokenizers.tokenizers']):
  m=importlib.import_module(name);p=Path(m.__file__);modules[name]={'file_name':p.name,'sha256':sha(p),'loaded_version':getattr(m,'__version__',None)}
 artifacts={}
 paths=[ROOT/p for p in files]
 for name in models:paths+=list((ROOT/'assets/models'/name).glob('*'))
 for p in paths:
  if p.is_file() and not p.name.startswith('._'):artifacts[str(p.relative_to(ROOT))]={'sha256':sha(p),'bytes':p.stat().st_size}
 if cuda:
  import torch,triton
  combined=importlib.import_module('mamba_ssm.ops.triton.ssd_combined');bindings={n:{'module':getattr(combined,n).__module__,'name':getattr(combined,n).__name__} for n in ['_chunk_cumsum_fwd','_chunk_state_fwd','_chunk_scan_fwd']}
  if os.getenv('STATE_DEBT_SCAN_PRECISION')=='fp64_cumsum' and any(v['module']!='ssd_precision_cuda' for v in bindings.values()):raise RuntimeError('Precision environment set but actual executing bindings differ')
 else:bindings={}

 return {'schema':2,'git_commit':head,'critical_source_clean':True,'git_dirty':bool(git('status','--porcelain')),'critical_file_sha256':manifest,'config':config,'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),'artifact_sha256':artifacts,'distribution_versions':packages,'executing_modules':modules,'active_combined_forward_bindings':bindings,'cuda_metadata_queried':cuda,'torch_loaded_version':torch.__version__ if cuda else None,'triton_loaded_version':triton.__version__ if cuda else None,'cuda_runtime':torch.version.cuda if cuda else None,'cuda_device':torch.cuda.get_device_name() if cuda else None,'triton_f32_default':os.getenv('TRITON_F32_DEFAULT'),'declared_precision_environment':os.getenv('STATE_DEBT_SCAN_PRECISION'),'precision_profile':('fp64_cumsum' if bindings and all(v['module']=='ssd_precision_cuda' for v in bindings.values()) else ('official_fp32_cumsum' if bindings and all(v['module'].startswith('mamba_ssm.') for v in bindings.values()) else 'CPU_ONLY_OR_CONTROLLED_BINDINGS')),'command':sys.argv,'unix_time':time.time(),'scope':'Actual current Git and executing files, including scripts/configs/vendor binary. Historical records are not rewritten.'}
def seal(directory):
 directory=Path(directory);files={str(p.relative_to(directory)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in directory.rglob('*') if p.is_file() and p.name!='seal.json'};write(directory/'seal.json',{'schema':1,'files':files,'sealed_unix':time.time()})
