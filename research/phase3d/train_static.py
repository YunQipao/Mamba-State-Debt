"""Small static physical LoRA baselines; prospective evidence and atomic resume."""
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,physical,add_adapters,trainable_state,restore_trainable,token_scores,evaluate
from phase3b0r_gate import setup
from phase3b0_run import CAL
from phase3a_run import Guard
from review_provenance import capture,write,seal

def atomic_save(value,path):
 temporary=path.with_suffix('.temporary.pt');torch.save(value,temporary);os.replace(temporary,path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--width',type=float,required=True)
 p.add_argument('--method',choices=['lm','kd','ssm'],required=True);p.add_argument('--resume',action='store_true');p.add_argument('--config',default='research/phase3d/config.json');a=p.parse_args()
 cfg=json.loads((ROOT/a.config).read_text());setup(cfg,cfg['model']);torch.set_grad_enabled(True)
 gate=cfg.get('gate_run','results/phase3d/gate-v5')
 assert json.loads((ROOT/gate/'summary.json').read_text())['status']=='PASS'
 assert json.loads((ROOT/gate/'provenance.json').read_text())['config']['model']==cfg['model'],'Gate belongs to a different model'
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=a.resume)
 record=capture({**cfg,**vars(a)},[a.config,'research/phase3d/TRAINING_PROTOCOL.md','research/phase3d/EVALUATION_PLAN.md',
 'research/phase3d/training.py','research/phase3d/train_static.py',cfg['data']+'/train.jsonl',cfg['data']+'/validation.jsonl',
 gate+'/seal.json',gate+'/provenance.json',CAL[cfg['model']]],models=[cfg['model']])
 record['execution_options']={'resume_requested':a.resume}
 record['protocol_sha256']=hashlib.sha256(json.dumps({k:v for k,v in record['config'].items() if k!='resume'},sort_keys=True).encode()).hexdigest()
 if a.resume:
  old=json.loads((out/'provenance.json').read_text())
  for field in ['git_commit','critical_file_sha256','artifact_sha256','executing_modules','active_combined_forward_bindings','protocol_sha256']:assert record[field]==old[field],field
  write(out/f'attempt-provenance-{len(list(out.glob("attempt-provenance-*")))+1}.json',record)
 else:write(out/'provenance.json',record)
 teacher=load_model(cfg['model']);teacher.requires_grad_(False)
 model,selection=physical(teacher,orders(cfg['model']),a.width)
 add_adapters(model,cfg['rank'],cfg['lora_alpha'],a.method=='ssm')
 params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
 train=[json.loads(s) for s in (ROOT/cfg['data']/'train.jsonl').read_text().splitlines()]
 valid=[json.loads(s) for s in (ROOT/cfg['data']/'validation.jsonl').read_text().splitlines()]
 guard=Guard();curve=[];start=0;best=float('inf');base_val=None;elapsed_before=0
 if a.resume and (out/'last.pt').exists():
  last=torch.load(out/'last.pt',map_location='cpu',weights_only=False);restore_trainable(model,last['trainable']);optimizer.load_state_dict(last['optimizer'])
  start=last['step'];best=last['best'];curve=last['curve'];base_val=last['base_val'];elapsed_before=last['elapsed'];torch.cuda.set_rng_state(last['cuda_rng'])
 else:
  base_val=evaluate(model,valid,256,teacher);write(out/'baseline-validation.json',base_val)
  full_val=evaluate(teacher,valid,256);write(out/'full-validation.json',full_val)
  curve=[{'step':0,'tokens':0,'validation_nll':sum(r['nll_sum'] for r in base_val)/sum(r['tokens'] for r in base_val),
          'validation_kl':sum(r['kl'] for r in base_val)/len(base_val)}]
 torch.cuda.reset_peak_memory_stats();begin=time.perf_counter();step_times=[]
 for step in range(start,cfg['steps']):
  guard.check();model.train();optimizer.zero_grad(set_to_none=True)
  ids=torch.tensor([r['tokens'] for r in train[step*cfg['batch']:(step+1)*cfg['batch']]],device='cuda')
  learning_rate=cfg['lr']*min(1.,(step+1)/cfg['warmup_steps'])*(.1+.9*.5*(1+math.cos(math.pi*step/cfg['steps'])))
  for group in optimizer.param_groups:group['lr']=learning_rate
  t=time.perf_counter();_,ce,kl=token_scores(model,ids,teacher if a.method!='lm' else None)
  loss=ce.mean() if kl is None else (1-cfg['distillation_weight'])*ce.mean()+cfg['distillation_weight']*kl.mean()
  assert torch.isfinite(loss);loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(grad)
  optimizer.step();torch.cuda.synchronize();step_times.append(time.perf_counter()-t)
  item={'step':step+1,'tokens':(step+1)*cfg['batch']*cfg['length'],'train_loss':float(loss),'train_ce':float(ce.mean()),
        'train_kl':float(kl.mean()) if kl is not None else None,'grad_norm':float(grad),'lr':learning_rate,'step_seconds':step_times[-1]}
  with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
  if (step+1)%cfg['validation_interval']==0 or step+1==cfg['steps']:
   model.eval();values=evaluate(model,valid,256,teacher)
   item={**item,'validation_nll':sum(r['nll_sum'] for r in values)/sum(r['tokens'] for r in values),
         'validation_kl':sum(r['kl'] for r in values)/len(values)};curve.append(item);write(out/'curve.json',curve)
   if item['validation_nll']<best:
    best=item['validation_nll'];atomic_save({'trainable':trainable_state(model),'step':step+1,'width':a.width,'method':a.method,'selection':selection},out/'best.pt')
    write(out/'best-validation.json',values)
   atomic_save({'step':step+1,'trainable':trainable_state(model),'optimizer':optimizer.state_dict(),'cuda_rng':torch.cuda.get_rng_state(),
      'best':best,'curve':curve,'base_val':base_val,'elapsed':elapsed_before+time.perf_counter()-begin},out/'last.pt')
   print(a.width,a.method,step+1,item['validation_nll'],flush=True)
 elapsed=elapsed_before+time.perf_counter()-begin
 write(out/'summary.json',{'status':'PASS','width':a.width,'method':a.method,'rank':cfg['rank'],'steps':cfg['steps'],
  'prediction_tokens':cfg['steps']*cfg['batch']*cfg['length'],'actual_logged_prediction_tokens':len((out/'steps.jsonl').read_text().splitlines())*cfg['batch']*cfg['length'],'trainable_parameters':sum(p.numel() for p in params),
  'model_parameters':sum(p.numel() for p in model.parameters()),'trainable_bytes':sum(p.numel()*p.element_size() for p in params),
  'teacher_resident':True,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'wall_training_validation_seconds':elapsed,
  'mean_measured_step_seconds':sum(step_times)/len(step_times),'best_validation_nll':best,
  'scope':'One seed, configured fixed token budget, validation checkpoint selection only. Peak includes resident full teacher. No test predictions.'})
 seal(out)

if __name__=='__main__':main()
