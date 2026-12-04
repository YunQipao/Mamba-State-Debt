"""Official trained MatMamba: native dense cache transplantation, no training."""
import argparse,copy,importlib,json,sys,types
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from phase3b0r_gate import setup
from phase3a_run import Guard
from phase3b0_run import TOL
from mamba_ssm.utils.generation import InferenceParams
from review_provenance import capture,write,seal
from runtime import assert_close

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--model',default='MatMamba-LM-130M-FineWeb');a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,a.model)
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 sources=[str(p.relative_to(ROOT)) for p in (ROOT/'third_party/MatMamba/matmamba').rglob('*.py')]
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/config.json','research/phase3d/TRAINING_PROTOCOL.md',
 'research/phase3d/matmamba_compatibility.py',cfg['data']+'/discovery.jsonl',*sources],models=[a.model,'gpt2']))
 package=types.ModuleType('official_matmamba');package.__path__=[str(ROOT/'third_party/MatMamba/matmamba')];sys.modules['official_matmamba']=package
 Mat=importlib.import_module('official_matmamba.mixer_seq_simple').MatMambaLMHeadModel
 model=Mat.from_pretrained(str(ROOT/'assets/models'/a.model),device='cuda',dtype=torch.float32).eval()
 def tier(level):
  for l in model.backbone.layers:l.mixer.mixnmatch=True;l.mixer.mixnmatch_dims=l.mixer.d_model//level;l.mixer.chunk_size=256
 def feed(par,ids):
  y=model(ids,inference_params=par).logits;par.seqlen_offset+=ids.shape[1];return y
 def decode(par,ids):return torch.cat([feed(par,t) for t in ids.split(1,dim=1)],dim=1)
 def score(logits,target):return F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction='none')
 rows=[json.loads(s) for s in (ROOT/cfg['data']/'discovery.jsonl').read_text().splitlines()];records=[];guard=Guard()
 write(out/'architecture.json',{'layers':len(model.backbone.layers),'d_model':model.config.d_model,
  'mixers':[{'heads':l.mixer.nheads,'headdim':l.mixer.headdim,'d_state':l.mixer.d_state,'groups':l.mixer.ngroups} for l in model.backbone.layers],
  'mapping':'Residual d_model and all layers retained. Prefix inner dimensions, selected head prefix. B/C channels at full Conv tail. Native dense cache retains inactive Conv/SSM from previous execution; missing entries zero from initial allocation.'})
 for r in rows[:8]:
  guard.check();ids=torch.tensor(r['gpt2_tokens'][:289],device='cuda')[None];pre,gap,post=ids[:,:128],ids[:,128:256],ids[:,256:288]
  tier(1);initial=InferenceParams(1024,1);feed(initial,pre)
  full=copy.deepcopy(initial);full_gap=decode(full,gap);full_end=copy.deepcopy(full);full_post=decode(full,post)
  # No-op switch interface agrees with native Full using identical initial cache.
  noop=copy.deepcopy(initial);tier(1);decode(noop,gap);tier(1);assert_close(decode(noop,post),full_post,TOL)
  for history in ('full_narrow_full','narrow_full'):
   tier(2)
   if history=='full_narrow_full':actual=copy.deepcopy(initial)
   else:actual=InferenceParams(1024,1);feed(actual,pre)
   yg=decode(actual,gap);end=copy.deepcopy(actual)
   for policy in ('freeze','zero'):
    branch=copy.deepcopy(end)
    if policy=='zero':
     for i,(cv,ss) in branch.key_value_memory_dict.items():
      m=model.backbone.layers[i].mixer;keep=m.nheads//2;features=keep*m.headdim
      cv[:,features:m.d_ssm].zero_();ss[:,keep:].zero_()
    tier(1);y=decode(branch,post);target=ids[:,257:289];base=score(full_post,target);values=score(y,target)-base
    states={str(i):{'conv_rel_l2':float((v[0]-full_end.key_value_memory_dict[i][0]).double().norm()/full_end.key_value_memory_dict[i][0].double().norm().clamp_min(1e-12)),
                   'ssm_rel_l2':float((v[1]-full_end.key_value_memory_dict[i][1]).double().norm()/full_end.key_value_memory_dict[i][1].double().norm().clamp_min(1e-12))} for i,v in end.key_value_memory_dict.items()}
    records.append({'id':r['id'],'input_sha256':__import__('hashlib').sha256(json.dumps(ids[0].tolist(),separators=(',',':')).encode()).hexdigest(),'source_document_sha256':r['document_sha256'],'history':history,'policy':policy,
     'gap_delta_nll':float((score(yg,ids[:,129:257])-score(full_gap,ids[:,129:257])).mean()),
     'w8_delta_nll':float(values[:8].mean()),'w32_delta_nll':float(values.mean()),'state':states,
     'cache_bytes':sum(t.numel()*t.element_size() for pair in end.key_value_memory_dict.values() for t in pair)})
   # Exact actual-token Full recompute reference cannot repair already produced logits.
   tier(1);recompute=InferenceParams(1024,1);feed(recompute,ids[:,:256]);assert_close(decode(recompute,post),full_post,TOL)
   for i,pair in full.key_value_memory_dict.items():
    for x,z in zip(pair,recompute.key_value_memory_dict[i]):assert_close(x,z,TOL)
   tier(2)
  write(out/'rows.json',records);print(a.model,r['id'],'PASS',flush=True)
 write(out/'summary.json',{'status':'PASS','model':a.model,'documents':8,'rows':len(records),
 'scope':'Official trained nested widths, new discovery only. No all-state equality claim after transplantation. Native dense cache; no compact-cache capacity gain.'});seal(out)

if __name__=='__main__':main()
