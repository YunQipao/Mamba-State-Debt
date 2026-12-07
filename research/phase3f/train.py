"""Pre-registered 2x2 static Native LoRA test. No dynamic state autograd."""
import argparse,gc,math,time
from common import *
from training import add_adapters,trainable_state,restore_trainable,merge
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--structure',choices=['gradient','joint','anchor','full'],required=True);p.add_argument('--objective',choices=['lm','memory','staged'],required=True);a=p.parse_args();data='results/phase3f/data-v1';mp='results/phase3e/mappings-v2/mappings.json';cfg,out=init(a.output,[mp,'research/phase3f/PROTOCOL.md','results/phase3f/training-gate-v1/seal.json',*[data+'/'+n+'.jsonl' for n in ('language-train','language-validation','memory-train','memory-validation')]]);assert json.loads((ROOT/'results/phase3f/training-gate-v1/summary.json').read_text())['status']=='PASS';torch.set_grad_enabled(True);master=load_model(cfg['model']).requires_grad_(False)
 selected=selection(a.structure)
 student=copy.deepcopy(master).requires_grad_(False) if a.structure=='full' else physical_selection(master,selected);torch.manual_seed(cfg['seed']);add_adapters(student,8,16);params=[p for p in student.parameters() if p.requires_grad];torch.manual_seed(cfg['seed']);opt=torch.optim.AdamW(params,lr=.0005,weight_decay=0.);guard=Guard();lang=rows(data+'/language-train.jsonl');mem=rows(data+'/memory-train.jsonl');valid=rows(data+'/language-validation.jsonl');vm=[r for r in rows(data+'/memory-validation.jsonl') if r['task']=='color'];rng=__import__('random').Random(cfg['seed']);rng.shuffle(lang);rng.shuffle(mem);steps=[];best=float('inf');best_step=0;start=time.monotonic();history=[]
 def validation():
  with torch.no_grad():
   nl=[];query=[]
   for r in valid:
    ids=torch.tensor(r['tokens'],device='cuda')[None];nl.append(float(nn.functional.cross_entropy(student(ids).logits[0,:-1].float(),ids[0,1:])))
   for r in vm:
    ids=torch.tensor(r['tokens'][:-1],device='cuda')[None];y=student(ids).logits[0,-1].float();query.append(float(-y.log_softmax(-1)[r['target_token']]))
  return {'language_nll':sum(nl)/len(nl),'query_nll':sum(query)/len(query),'selection_score':sum(nl)/len(nl)}
 initial=validation();write(out/'initial.json',initial)
 for step in range(256):
  guard.check();t=time.monotonic();mixed=a.objective=='memory' or (a.objective=='staged' and step>=128)
  if not mixed:sample=lang[4*step:4*step+4]
  elif a.objective=='staged':
   j=step-128;sample=lang[512+2*j:514+2*j]+mem[2*j:2*j+2]
  else:sample=lang[2*step:2*step+2]+mem[2*step:2*step+2]
  assert len(sample)==4;ids=torch.tensor([r['tokens'] for r in sample],device='cuda');opt.zero_grad(set_to_none=True)
  with torch.no_grad():teacher=master(ids).logits[:,:-1].float();pteacher=teacher.softmax(-1);logteacher=teacher.log_softmax(-1)
  y=student(ids).logits[:,:-1].float();ce=nn.functional.cross_entropy(y.flatten(0,1),ids[:,1:].flatten(),reduction='none').reshape(4,256);kl=(pteacher*(logteacher-y.log_softmax(-1))).sum(-1);per=.5*ce+.5*kl;per_sample=per.mean(-1)
  if mixed:per_sample=torch.cat((per_sample[:2],.5*per_sample[2:]+.5*per[2:,-1]))
  loss=per_sample.mean();loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params);opt.param_groups[0]['lr']=.0005*min((step+1)/16,1)*.5*(1+math.cos(math.pi*max(0,step+1-16)/240));opt.step();torch.cuda.synchronize();r={'step':step+1,'loss':float(loss),'ce':float(ce.mean()),'kl':float(kl.mean()),'seconds':time.monotonic()-t,'mixed':mixed,'sample_ids':[r['id'] for r in sample],'prediction_tokens':1024};steps.append(r)
  with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
  if (step+1)%32==0:
   val=validation();history.append({'step':step+1,**val});print(a.structure,a.objective,step+1,val,flush=True)
   if val['selection_score']<best:
    best=val['selection_score'];best_step=step+1;torch.save({'trainable':trainable_state(student),'selection':selected,'structure':a.structure,'objective':a.objective,'model':cfg['model'],'rank':8,'alpha':16,'step':step+1},out/'best.pt')
   write(out/'validation.json',history)
  del teacher,pteacher,logteacher,y,ce,kl,per,loss
 torch.save({'trainable':trainable_state(student),'selection':selected,'structure':a.structure,'objective':a.objective},out/'last.pt');ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);restore_trainable(student,ck['trainable']);ids=torch.tensor(valid[0]['tokens'],device='cuda')[None]
 with torch.no_grad():
  expected=student(ids).logits;merge(student);merge_error=assert_close(student(ids).logits,expected,TOL);cache=InferenceParams(1024,1);student(ids[:,:128],inference_params=cache);cache.seqlen_offset=128;actual=student(ids[:,128:129],inference_params=cache).logits;gate=assert_close(actual,student(ids[:,:129]).logits[:,-1:],TOL)
 write(out/'summary.json',{'status':'PASS','structure':a.structure,'objective':a.objective,'prediction_tokens':262144,'steps':256,'trainable_parameters':sum(p.numel() for p in params),'trainable_bytes':sum(p.numel()*p.element_size() for p in params),'best_step':best_step,'best_score':best,'initial_validation':initial,'natural_prediction_tokens':sum(512 if r['mixed'] else 1024 for r in steps),'memory_prediction_tokens':sum(512 if r['mixed'] else 0 for r in steps),'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'merge':merge_error,'scan_step':gate,'scope':'One fixed-budget static Native training seed; no confirmation predictions, no dynamic training.'});seal(out)
if __name__=='__main__':main()
