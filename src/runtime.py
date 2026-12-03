import hashlib,json,subprocess,sys,time,platform,os,importlib.metadata as md
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
def digest(x): return hashlib.sha256(x).hexdigest()
def provenance(config):
    """Legacy schema1 for historical checks; primary future runs use review_provenance.capture with explicit consumed artifacts."""
    versions={}
    for x in ['torch','mamba_ssm','causal_conv1d','pytorch-triton','transformers','datasets','huggingface-hub']:
        try: versions[x]=md.version(x)
        except md.PackageNotFoundError: versions[x]=None
    def git(*args):
        result=subprocess.run(['git','-C',str(ROOT),*args],capture_output=True,text=True)
        if result.returncode: raise RuntimeError('Git provenance unavailable; stop before model execution: '+result.stderr.strip())
        return result.stdout.strip()
    return {'config':config,'config_sha256':digest(json.dumps(config,sort_keys=True).encode()),'git_commit':git('rev-parse','HEAD'),'git_dirty':bool(git('status','--porcelain')),'source_sha256':{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in list((ROOT/'src').glob('*.py'))+list((ROOT/'tests').glob('*.py'))},'command':sys.argv,'python':platform.python_version(),'versions':versions,'scan_precision_profile':os.environ.get('STATE_DEBT_SCAN_PRECISION','official_fp32_cumsum'),'triton_f32_default':os.environ.get('TRITON_F32_DEFAULT'),'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else None,'unix_time':time.time()}
def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def errors(a,b):
    a=a.float(); b=b.float(); d=a-b
    return {'relative_l2':float(d.norm()/b.norm().clamp_min(1e-12)), 'max_abs':float(d.abs().max())}
def assert_close(a,b,tol):
    e=errors(a,b)
    assert torch.allclose(a.float(),b.float(),atol=tol['atol'],rtol=tol['rtol']) and e['relative_l2']<=tol['relative_l2'],e
    return e

def model_architecture(model):
    fields=['d_model','d_state','d_conv','d_ssm','nheads','headdim','ngroups','chunk_size','rmsnorm','norm_before_gate']
    return {'parameter_count':sum(p.numel() for p in model.parameters()),'weight_dtype':str(next(model.parameters()).dtype),'vocabulary_size':model.lm_head.out_features,'mixers':[{'layer':i,'class':layer.mixer.__class__.__name__,**{k:getattr(layer.mixer,k,None) for k in fields}} for i,layer in enumerate(model.backbone.layers)]}

if os.environ.get("STATE_DEBT_SCAN_PRECISION")=="fp64_cumsum":
    from scan_precision import enable
    enable()
