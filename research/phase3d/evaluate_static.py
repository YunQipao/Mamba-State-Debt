"""Fixed-checkpoint paired quality, retaining token-level metrics and greedy tasks."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,physical,add_adapters,restore_trainable,merge
from phase3b0r_gate import setup
from phase3b0_run import CAL,TOL
from phase3a_run import Guard
from mamba_ssm.utils.generation import InferenceParams
from review_provenance import capture,write,seal
from runtime import assert_close

def load_candidate(base,order,run,cfg):
 trained=json.loads((ROOT/run/'provenance.json').read_text())['config']
 for key in ('model','rank','lora_alpha'):assert trained[key]==cfg[key],f'Checkpoint config mismatch: {key}'
 checkpoint=torch.load(ROOT/run/'best.pt',map_location='cpu',weights_only=False)
 model,sel=physical(base,order,checkpoint['width']);add_adapters(model,cfg['rank'],cfg['lora_alpha'],checkpoint['method']=='ssm')
 assert sel==checkpoint['selection'],'Checkpoint head mapping mismatch'
 restore_trainable(model,checkpoint['trainable']);return model.eval(),checkpoint

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--split',choices=['discovery','validation','test'],required=True)
 p.add_argument('--runs',nargs='*',default=[]);p.add_argument('--tasks',action='store_true');a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model'])
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 artifacts=['research/phase3d/config.json','research/phase3d/TRAINING_PROTOCOL.md','research/phase3d/training.py',
 'research/phase3d/evaluate_static.py',cfg['data']+'/'+a.split+'.jsonl',CAL[cfg['model']]]
 artifacts += [run+'/'+file for run in a.runs for file in ('best.pt','summary.json','seal.json')]
 if a.tasks:artifacts += ['results/phase3d/tasks-v1/recall-test.jsonl','results/phase3d/tasks-v1/lambada-test.jsonl']
 write(out/'provenance.json',capture({**cfg,**vars(a)},artifacts,models=[cfg['model'],'gpt-neox-20b']))
 base=load_model(cfg['model']);base.requires_grad_(False);order=orders(cfg['model']);candidates={'full':base};info={}
 for f in cfg['widths']:candidates[f'untrained-{f:g}']=physical(base,order,f)[0]
 for run in a.runs:
  name=Path(run).name;model,ck=load_candidate(base,order,run,cfg)
  probe=json.loads((ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()[0]);ids=torch.tensor(probe['tokens'][:65],device='cuda')[None]
  before=model(ids).logits;merge(model);assert_close(model(ids).logits,before,TOL)
  whole=InferenceParams(256,1);expected=model(ids,inference_params=whole).logits
  incremental=InferenceParams(256,1);pieces=[model(ids[:,:32],inference_params=incremental).logits];incremental.seqlen_offset=32
  for token in ids[:,32:].split(1,dim=1):pieces.append(model(token,inference_params=incremental).logits);incremental.seqlen_offset+=1
  cache_gate={'logits':assert_close(torch.cat(pieces,dim=1),expected,TOL),'cache':[assert_close(v,whole.key_value_memory_dict[i][j],TOL) for i,pair in incremental.key_value_memory_dict.items() for j,v in enumerate(pair)]}
  candidates[name]=model;info[name]={'cache_gate':cache_gate,'selected_step':ck['step'],'width':ck['width'],'method':ck['method']}
 rows=[json.loads(s) for s in (ROOT/cfg['data']/(a.split+'.jsonl')).read_text().splitlines()];records=[];guard=Guard()
 for r in rows:
  guard.check();ids=torch.tensor(r['tokens'][:513],device='cuda')[None];full=base(ids).logits[:,:-1]
  teacher=full.log_softmax(-1);prob=teacher.exp()
  for name,model in candidates.items():
   y=full if name=='full' else model(ids).logits[:,:-1]
   loss=F.cross_entropy(y.flatten(0,1),ids[:,1:].flatten(),reduction='none')
   kl=(prob*(teacher-y.log_softmax(-1))).sum(-1).flatten();agree=(y.argmax(-1)==full.argmax(-1)).flatten()
   records.append({'id':r['id'],'source_cohort_input_sha256':r['input_sha256'],
      'input_sha256':hashlib.sha256(json.dumps(ids[0].tolist(),separators=(',',':')).encode()).hexdigest(),'strategy':name,'tokens':loss.numel(),
      'nll':loss.double().cpu().tolist(),'kl':kl.double().cpu().tolist(),'top1':agree.cpu().tolist()})
  write(out/'rows.json',records)
 if a.tasks:
  tasks=[]
  for task in ('recall','lambada'):
   data=[json.loads(s) for s in (ROOT/'results/phase3d/tasks-v1'/(task+'-test.jsonl')).read_text().splitlines()]
   for r in data:
    guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];target=[r['target_token']] if task=='recall' else r['target']
    for name,model in candidates.items():
     par=InferenceParams(2048,1);logits=model(ids,inference_params=par,num_last_tokens=1).logits;par.seqlen_offset=ids.shape[1]
     first_target_probability=float(logits[0,-1].float().softmax(-1)[target[0]]);generated=[]
     for _ in target:
      token=logits[:,-1].argmax(-1)[:,None];generated.append(token.item());logits=model(token,inference_params=par,num_last_tokens=1).logits;par.seqlen_offset+=1
     tasks.append({'task':task,'id':r['id'],'family_id':r.get('family_id',r['id']),'strategy':name,'target':target,'generated':generated,'correct':generated==target,
       'context_token_sha256':hashlib.sha256(json.dumps(r['tokens'],separators=(',',':')).encode()).hexdigest(),'first_target_probability':first_target_probability})
   write(out/'tasks.json',tasks)
 write(out/'summary.json',{'status':'PASS','split':a.split,'documents':len(rows),'strategies':list(candidates),'checkpoint_selection':info,
  'scope':'Document-paired teacher-forced metrics, merged physical adapters. Greedy target-span exact match separate; original full-vocab logits not retained.'});seal(out)

if __name__=='__main__':main()
