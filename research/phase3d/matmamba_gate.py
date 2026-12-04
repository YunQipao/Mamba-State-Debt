"""New official nested-width interface: scan/step/cache and corruption gates."""
import argparse,copy,importlib,json,sys,types
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from phase3b0r_gate import setup
from phase3b0_run import TOL
from gate import compare
from review_provenance import capture,write,seal
from runtime import assert_close
from mamba_ssm.utils.generation import InferenceParams
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());name='MatMamba-LM-130M-FineWeb';setup(cfg,name)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 sources=[str(p.relative_to(ROOT)) for p in (ROOT/'third_party/MatMamba/matmamba').rglob('*.py')]
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/matmamba_gate.py','research/phase3d/gate.py',
 'research/phase3d/config.json',cfg['data']+'/calibration.jsonl',*sources],models=[name,'gpt2']))
 package=types.ModuleType('official_matmamba');package.__path__=[str(ROOT/'third_party/MatMamba/matmamba')];sys.modules['official_matmamba']=package
 model=importlib.import_module('official_matmamba.mixer_seq_simple').MatMambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/name),device='cuda',dtype=torch.float32).eval()
 for layer in model.backbone.layers:layer.mixer.use_mem_eff_path=False
 r=json.loads((ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()[0]);ids=torch.tensor(r['gpt2_tokens'][:265],device='cuda')[None];records=[]
 for level in (1,2):
  for layer in model.backbone.layers:layer.mixer.mixnmatch=True;layer.mixer.mixnmatch_dims=layer.mixer.d_model//level;layer.mixer.chunk_size=256
  whole=InferenceParams(512,1);expected=model(ids,inference_params=whole).logits
  inc=InferenceParams(512,1);parts=[model(ids[:,:128],inference_params=inc).logits];inc.seqlen_offset=128
  for token in ids[:,128:].split(1,dim=1):parts.append(model(token,inference_params=inc).logits);inc.seqlen_offset+=1
  checks={'scan_step':assert_close(torch.cat(parts,1),expected,TOL),
   'states':[assert_close(t,whole.key_value_memory_dict[i][j],TOL) for i,v in inc.key_value_memory_dict.items() for j,t in enumerate(v)]}
  if level==1:
   for layer in model.backbone.layers:layer.mixer.mixnmatch=False
   checks['full_native']=assert_close(model(ids).logits,expected,TOL)
   for layer in model.backbone.layers:layer.mixer.mixnmatch=True
  clean=copy.deepcopy(inc);token=ids[:,-1:];reference=model(token,inference_params=clean).logits
  for corruption in ('wrong_state_index','missing_conv_history'):
   bad=copy.deepcopy(inc)
   for cv,ss in bad.key_value_memory_dict.values():
    if corruption=='wrong_state_index':ss.copy_(ss.roll(1,1))
    else:cv.zero_()
   checks[corruption+'_rejected']=not compare(model(token,inference_params=bad).logits,reference,TOL)['pass']
   assert checks[corruption+'_rejected'],corruption
  records.append({'level':level,'checks':checks});write(out/'cases.json',records)
 write(out/'summary.json',{'status':'PASS','conditions':2,'scope':'New official MatMamba width interface, original FP32 tolerances; no training or broad H2 confirmation.'});seal(out)
if __name__=='__main__':main()
