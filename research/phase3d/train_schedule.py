"""Ordinary shared-width CE/KD and random switch baselines; no novel loss."""
import argparse,copy,hashlib,json,math,random,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,add_adapters,trainable_state,restore_trainable
from functional_schedule import FunctionalSchedule
from train_static import atomic_save
from phase3b0r_gate import setup
from phase3b0_run import CAL
from phase3a_run import Guard
from review_provenance import capture,write,seal

def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['static-ce','static-kd','switch-ce','switch-kd'],required=True);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());cfg['seed']=847229;setup(cfg,cfg['model']);torch.set_grad_enabled(True)
 assert json.loads((ROOT/'results/phase3d/functional-gate-v1/summary.json').read_text())['status']=='PASS'
 d1=ROOT/'results/phase3d/w83-kd';narrow=json.loads((d1/'best-validation.json').read_text());full=json.loads((d1/'full-validation.json').read_text())
 assert sum(r['nll'] for r in narrow)/len(narrow)-sum(r['nll'] for r in full)/len(full)<=.1,'D1 validation gate not met'
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=a.resume)
 record=capture({**cfg,**vars(a)},['research/phase3d/config.json','research/phase3d/D2_PROTOCOL.md','research/phase3d/train_schedule.py','research/phase3d/training.py',
 'research/phase3d/train_static.py','research/phase3d/functional_schedule.py','results/phase3d/functional-gate-v1/seal.json','results/phase3d/w83-kd/seal.json','results/phase3d/w83-kd/best-validation.json','results/phase3d/w83-kd/full-validation.json',cfg['data']+'/train.jsonl',cfg['data']+'/validation.jsonl',CAL[cfg['model']]],models=[cfg['model']])
 record['execution_options']={'resume_requested':a.resume};record['protocol_sha256']=hashlib.sha256(json.dumps({k:v for k,v in record['config'].items() if k!='resume'},sort_keys=True).encode()).hexdigest()
 if a.resume:
  old=json.loads((out/'provenance.json').read_text())
  for field in ['git_commit','critical_file_sha256','artifact_sha256','executing_modules','active_combined_forward_bindings','protocol_sha256']:assert record[field]==old[field],field
  write(out/f'attempt-provenance-{len(list(out.glob("attempt-provenance-*")))+1}.json',record)
 else:write(out/'provenance.json',record)
 teacher=load_model(cfg['model']);teacher.requires_grad_(False);model=copy.deepcopy(teacher);add_adapters(model,cfg['rank'],cfg['lora_alpha'])
 runner=FunctionalSchedule(model,orders(cfg['model']),[1.,2/3,5/6]);params=[p for p in model.parameters() if p.requires_grad]
 optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=0.)
 train=[json.loads(s) for s in (ROOT/cfg['data']/'train.jsonl').read_text().splitlines()];valid=[json.loads(s) for s in (ROOT/cfg['data']/'validation.jsonl').read_text().splitlines()]
 patterns=[(1.,2/3,1.),(1.,5/6,1.),(2/3,1.,5/6),(5/6,2/3,1.),(1.,5/6,2/3),(2/3,5/6,1.)];rng=random.Random(847229)
 schedules=[list(zip((64,128,65),rng.choice(patterns))) if a.method.startswith('switch') else [(257,(1.,2/3,5/6)[i%3])] for i in range(cfg['steps'])]
 guard=Guard();curve=[];start=0;best=float('inf');elapsed_before=0
 def validate():
  values=[]
  with torch.no_grad():
   for r in valid:
    guard.check();ids=torch.tensor(r['tokens'][:257],device='cuda')[None];logits,_=runner(ids,[(64,1.),(64,5/6),(129,1.)])
    ce=F.cross_entropy(logits[:,:-1].flatten(0,1),ids[:,1:].flatten(),reduction='none');values.append({'id':r['id'],'nll':float(ce.mean())})
  return values
 if a.resume and (out/'last.pt').exists():
  last=torch.load(out/'last.pt',map_location='cpu',weights_only=False);restore_trainable(model,last['trainable']);optimizer.load_state_dict(last['optimizer'])
  start=last['step'];best=last['best'];curve=last['curve'];elapsed_before=last['elapsed'];torch.cuda.set_rng_state(last['cuda_rng'])
 else:
  values=validate();write(out/'baseline-validation.json',values);curve=[{'step':0,'tokens':0,'validation_nll':sum(r['nll'] for r in values)/len(values)}]
 torch.cuda.reset_peak_memory_stats();begin=time.perf_counter();times=[]
 for step in range(start,cfg['steps']):
  guard.check();optimizer.zero_grad(set_to_none=True);ids=torch.tensor([r['tokens'] for r in train[step*cfg['batch']:(step+1)*cfg['batch']]],device='cuda')
  lr=cfg['lr']*min(1.,(step+1)/cfg['warmup_steps'])*(.1+.9*.5*(1+math.cos(math.pi*step/cfg['steps'])))
  for group in optimizer.param_groups:group['lr']=lr
  t=time.perf_counter();logits,_=runner(ids,schedules[step]);logits=logits[:,:-1];ce=F.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten());kl=None
  if a.method.endswith('kd'):
   with torch.no_grad():tt=teacher(ids).logits[:,:-1].log_softmax(-1);prob=tt.exp()
   kl=(prob*(tt-logits.log_softmax(-1))).sum(-1).mean()
  loss=ce if kl is None else .5*(ce+kl);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step();torch.cuda.synchronize();times.append(time.perf_counter()-t)
  item={'step':step+1,'tokens':(step+1)*cfg['batch']*cfg['length'],'train_loss':float(loss),'train_ce':float(ce),'train_kl':float(kl) if kl is not None else None,
   'grad_norm':float(norm),'lr':lr,'step_seconds':times[-1],'schedule':schedules[step]}
  with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
  if (step+1)%32==0:
   values=validate();item={**item,'validation_nll':sum(r['nll'] for r in values)/len(values)};curve.append(item);write(out/'curve.json',curve)
   if item['validation_nll']<best:
    best=item['validation_nll'];atomic_save({'trainable':trainable_state(model),'step':step+1,'method':a.method,'widths':[1.,2/3,5/6]},out/'best.pt');write(out/'best-validation.json',values)
   atomic_save({'step':step+1,'trainable':trainable_state(model),'optimizer':optimizer.state_dict(),'cuda_rng':torch.cuda.get_rng_state(),'best':best,'curve':curve,'elapsed':elapsed_before+time.perf_counter()-begin},out/'last.pt')
   print(a.method,step+1,item['validation_nll'],flush=True)
 ledger={str(f):0 for f in (1.,2/3,5/6)}
 for schedule in schedules:
  offset=0
  for length,f in schedule:ledger[str(f)]+=max(0,min(offset+length,256)-offset)*cfg['batch'];offset+=length
 write(out/'summary.json',{'status':'PASS','method':a.method,'prediction_tokens':262144,'actual_logged_prediction_tokens':len((out/'steps.jsonl').read_text().splitlines())*1024,
 'trainable_parameters':sum(p.numel() for p in params),'prediction_tokens_by_width':ledger,'best_validation_nll':best,'wall_training_validation_seconds':elapsed_before+time.perf_counter()-begin,
 'mean_measured_step_seconds':sum(times)/len(times),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
 'scope':'Existing shared static/random switch CE/KD baselines. Dense functional Freeze of inactive Conv/SSM; resident teacher and width layouts included. No new compatibility loss or deployment speed claim.'});seal(out)
if __name__=='__main__':main()
