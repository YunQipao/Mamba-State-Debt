"""Official nested-width comparator on the independently frozen Phase3F texts.

Adapted StageD loader for a newly frozen independent confirmation. Tokenizers,
pretraining, and head tying differ; compare task ability, not raw token NLL.
"""
import argparse,hashlib,importlib,json,sys,types
from pathlib import Path
import torch
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from phase3b0r_gate import setup
from phase3a_run import Guard
from mamba_ssm.utils.generation import InferenceParams
from review_provenance import capture,write,seal
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((ROOT/'research/phase3f/config.json').read_text());name='MatMamba-LM-130M-FineWeb';setup(cfg,name)
 assert json.loads((ROOT/'results/phase3d/matmamba-gate-v1/summary.json').read_text())['status']=='PASS'
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);data='results/phase3f/data-v1/memory-confirmation.jsonl'
 sources=[str(p.relative_to(ROOT)) for p in (ROOT/'third_party/MatMamba/matmamba').rglob('*.py')]
 write(out/'provenance.json',capture({**cfg,**vars(a),'model':name,'reference_model':cfg['model'],'precision':'float32','scope':'Frozen Phase3F independent same-text architecture comparator'},
 ['research/phase3f/matmamba.py','research/phase3f/config.json','research/phase3f/PROTOCOL.md',data,'results/phase3d/matmamba-gate-v1/seal.json',*sources],models=[name,'gpt2','gpt-neox-20b']))
 neo=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);gpt=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt2',local_files_only=True)
 package=types.ModuleType('official_matmamba');package.__path__=[str(ROOT/'third_party/MatMamba/matmamba')];sys.modules['official_matmamba']=package
 model=importlib.import_module('official_matmamba.mixer_seq_simple').MatMambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/name),device='cuda',dtype=torch.float32).eval()
 rows=[];inputs=[];guard=Guard()
 for r in [json.loads(s) for s in (ROOT/data).read_text().splitlines()]:
  guard.check();text=neo.decode(r['tokens']);target=neo.decode([r['target_token']]);tokens=gpt.encode(text,add_special_tokens=False);labels=gpt.encode(target,add_special_tokens=False)
  assert gpt.decode(tokens)==text and gpt.decode(labels)==target
  inputs.append({'id':r['id'],'family_id':r['family_id'],'tokens':tokens,'target':labels,'source_neox_input_sha256':hashlib.sha256(json.dumps(r['tokens'],separators=(',',':')).encode()).hexdigest()})
  for level in (1,2):
   for layer in model.backbone.layers:layer.mixer.use_mem_eff_path=False;layer.mixer.chunk_size=256;layer.mixer.mixnmatch=True;layer.mixer.mixnmatch_dims=layer.mixer.d_model//level
   ids=torch.tensor(tokens,device='cuda')[None];par=InferenceParams(4096,1);logits=model(ids,inference_params=par,num_last_tokens=1).logits;par.seqlen_offset=ids.shape[1];generated=[];first=float(logits[0,-1].softmax(-1)[labels[0]])
   for _ in labels:
    token=logits[:,-1].argmax(-1)[:,None];generated.append(token.item());logits=model(token,inference_params=par,num_last_tokens=1).logits;par.seqlen_offset+=1
   rows.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'query_number':r.get('query_number',1),'delay':r['delay_inserted_tokens'],'level':level,'width':1/level,'target':labels,'generated':generated,'correct':generated==labels,'first_target_probability':first})
  write(out/'rows.json',rows)
 write(out/'inputs.json',inputs);write(out/'summary.json',{'status':'PASS','families':128,'variants':256,'delays':[32,128,512],'widths':[1.,.5],
 'scope':'Official trained MatMamba quality comparator, same exact prompt/target strings re-tokenized. Independent frozen cohort; no raw NLL or training-cost equality claim. Dense cache, no physical deployment speed claim.'});seal(out)
if __name__=='__main__':main()
