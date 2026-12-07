"""Bounded static two-seed Head83% factorial; ordinary training, no state autograd."""
import argparse,random,math,gc
from common import *
from selection import head_selection
from training import add_adapters,trainable_state,restore_trainable,merge
from prepare_phase3a_data import token_hash
from quality import gate_native

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--structure',choices=['gradient','joint'],required=True);p.add_argument('--objective',choices=['lm','mixed-total','mixed-language'],required=True);p.add_argument('--seed',type=int,choices=[1207094,1207095],required=True);a=p.parse_args();data='results/phase3g/data-v2';extras=[data+'/language-train.jsonl',data+'/language-validation.jsonl',data+'/memory-train.jsonl','results/phase3f/training-gate-v1/seal.json','results/phase3e/mappings-v2/mappings.json','research/phase3g/AUXILIARY_PROTOCOL.md'];cfg,out=init(a.output,extras,spec={'training_seed':a.seed,'structure':a.structure,'objective':a.objective,'precision_scope':'Static Native inference/merge and inherited local VJP only; original full-chain gradient boundary remains unresolved'});assert json.loads((ROOT/'results/phase3f/training-gate-v1/summary.json').read_text())['status']=='PASS';torch.set_grad_enabled(True);master=load_model(cfg['model']).requires_grad_(False);sel=head_selection(a.structure,20);student=physical_selection(master,sel);cal=rows(data+'/language-validation.jsonl')[0];assert gate_native(student,cal)['pass'];torch.manual_seed(a.seed);add_adapters(student,8,16);parameters=[p for p in student.parameters() if p.requires_grad];opt=torch.optim.AdamW(parameters,lr=.0005,weight_decay=0);natural=[]
 for r in rows(data+'/language-train.jsonl'):
  for offset in range(0,1024,256):natural.append({'id':r['id']+f'/chunk{offset}','tokens':r['tokens'][offset:offset+257],'memory':False})
 # Fresh color-only training. Exactly32 distractors and full facts; no held-out relation.
 fill=rows(data+'/memory-train.jsonl')[0]['tokens'][:32];pad=lambda n:(fill*((n+len(fill)-1)//len(fill)))[:n];memory=[]
 for r in rows(data+'/memory-train.jsonl'):
  if r['task']!='color':continue
  ids=r['tokens'][:r['facts_end']]+pad(32)+r['query_tokens'];extra=len(ids)-256
  if extra>0:assert extra<=r['facts_start'];ids=ids[extra:]
  else:ids=pad(-extra)+ids
  assert len(ids)==256;memory.append({'id':r['id']+'/aux-delay32','tokens':ids+[r['target_token']],'memory':True})
 assert len(natural)==512 and len(memory)==256 and all(len(r['tokens'])==257 for r in natural+memory);rng=random.Random(a.seed);rng.shuffle(natural);rng.shuffle(memory);samples=natural if a.objective=='lm' else natural[:256]+memory if a.objective=='mixed-total' else natural+memory;rng.shuffle(samples);steps=len(samples)//4;valid=rows(data+'/language-validation.jsonl');guard=Guard();history=[];trace=[];best=float('inf');beststep=0;started=time.monotonic()
 def validation():
  with torch.no_grad():
   vals=[]
   for r in valid:
    ids=torch.tensor(r['tokens'],device='cuda')[None];vals.append(float(nn.functional.cross_entropy(student(ids).logits[0,:-1].float(),ids[0,1:])))
  return sum(vals)/len(vals)
 write(out/'initial.json',{'language_nll':validation()})
 for step in range(steps):
  guard.check();sample=samples[4*step:4*step+4];ids=torch.tensor([r['tokens'] for r in sample],device='cuda');mask=torch.tensor([r['memory'] for r in sample],device='cuda');opt.zero_grad(set_to_none=True)
  with torch.no_grad():t=master(ids).logits[:,:-1].float();pt=t.softmax(-1);lt=t.log_softmax(-1)
  y=student(ids).logits[:,:-1].float();ce=nn.functional.cross_entropy(y.flatten(0,1),ids[:,1:].flatten(),reduction='none').reshape(4,256);kl=(pt*(lt-y.log_softmax(-1))).sum(-1);per=.5*ce+.5*kl;mean=per.mean(-1);loss=torch.where(mask,.5*mean+.5*per[:,-1],mean).mean();loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters);opt.param_groups[0]['lr']=.0005*min((step+1)/16,1)*.5*(1+math.cos(math.pi*max(0,step+1-16)/max(1,steps-16)));opt.step();r={'step':step+1,'loss':float(loss),'sample_ids':[r['id'] for r in sample],'natural_tokens':sum(not r['memory'] for r in sample)*256,'memory_tokens':sum(r['memory'] for r in sample)*256};trace.append(r)
  with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
  if (step+1)%32==0 or step+1==steps:
   value=validation();history.append({'step':step+1,'language_nll':value});write(out/'validation.json',history);print(a.structure,a.objective,a.seed,step+1,value,flush=True)
   if value<best:best=value;beststep=step+1;torch.save({'trainable':trainable_state(student),'selection':sel,'structure':a.structure,'model':cfg['model'],'rank':8,'alpha':16,'seed':a.seed,'step':step+1},out/'best.pt')
  del t,pt,lt,y,ce,kl,per,loss
 ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);restore_trainable(student,ck['trainable']);ids=torch.tensor(valid[0]['tokens'],device='cuda')[None]
 with torch.no_grad():
  before=student(ids).logits;merge(student);after=student(ids).logits
  try:merge_check={**assert_close(after,before,TOL),'pass':True}
  except AssertionError:merge_check={**errors(after,before),'pass':False}
  gate=gate_native(student,cal)
 write(out/'summary.json',{'status':'PASS' if gate['pass'] and merge_check['pass'] else 'NUMERICAL_REJECTED','structure':a.structure,'objective':a.objective,'seed':a.seed,'prediction_tokens':len(samples)*256,'natural_prediction_tokens':sum(r['natural_tokens'] for r in trace),'memory_prediction_tokens':sum(r['memory_tokens'] for r in trace),'steps':steps,'best_step':beststep,'best_validation_nll':best,'trainable_parameters':sum(p.numel() for p in parameters),'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'merge':merge_check,'gate':gate,'scope':'Two-seed static ordinary CE/KD ablation, color only synthetic training, digit/direction tasks held out. Fixed language mixed has50% extra tokens/steps, not equal total compute. Full-chain numerical gradient qualification remains unresolved; no new training method claim.'});seal(out)
if __name__=='__main__':main()
