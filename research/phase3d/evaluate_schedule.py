"""Pre-frozen held-out natural-switch metrics, own-Full and teacher separated."""
import argparse,copy,hashlib,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,add_adapters,restore_trainable
from evaluate_static import load_candidate
from functional_schedule import FunctionalSchedule
from phase3b0r_gate import setup
from phase3b0_run import CAL,TOL
from phase3a_run import Guard
from review_provenance import capture,write,seal
from runtime import assert_close

class IndependentRunner(FunctionalSchedule):
 """Independent narrow LoRA switches OFF at Full; explicit parameter-history control."""
 def mixer(self,m,x,layout,state):
  old=(m.in_proj.scale,m.out_proj.scale)
  if layout['heads'].numel()==m.nheads:m.in_proj.scale=m.out_proj.scale=0.
  try:return super().mixer(m,x,layout,state)
  finally:m.in_proj.scale,m.out_proj.scale=old

def state_errors(actual,full):
 return [{'layer':i,**{kind:{'relative_l2':float((x-y).double().norm()/y.double().norm().clamp_min(1e-20)),'max_abs':float((x-y).abs().max())}
  for kind,x,y in [('conv',a[0],f[0]),('ssm',a[1],f[1])]}} for i,(a,f) in enumerate(zip(actual,full))]
def scores(y,ids):return F.cross_entropy(y[:,:-1].flatten(0,1),ids[:,1:].flatten(),reduction='none')

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--runs',nargs='+',required=True);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model'])
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 artifacts=['research/phase3d/config.json','research/phase3d/D2_PROTOCOL.md','research/phase3d/evaluate_schedule.py','research/phase3d/training.py',
 'research/phase3d/functional_schedule.py','research/phase3d/evaluate_static.py',cfg['data']+'/test.jsonl',cfg['data']+'/calibration.jsonl',
 'results/phase3d/tasks-v1/recall-test.jsonl','results/phase3d/w83-kd/best.pt','results/phase3d/w83-kd/seal.json',CAL[cfg['model']]]
 artifacts += [run+'/'+f for run in a.runs for f in ('best.pt','summary.json','seal.json')]
 write(out/'provenance.json',capture({**cfg,**vars(a),'conditions':[[5/6,32],[5/6,192],[3/4,128]]},artifacts,models=[cfg['model']]))
 teacher=load_model(cfg['model']);teacher.requires_grad_(False);order=orders(cfg['model']);guard=Guard();records=[];tasks=[]
 docs=[json.loads(s) for s in (ROOT/cfg['data']/'test.jsonl').read_text().splitlines()];recall=[json.loads(s) for s in (ROOT/'results/phase3d/tasks-v1/recall-test.jsonl').read_text().splitlines()]
 for name,run in [('untrained',None),('independent-83','results/phase3d/w83-kd'),*[(Path(r).name,r) for r in a.runs]]:
  model=copy.deepcopy(teacher);add_adapters(model,cfg['rank'],cfg['lora_alpha']);cls=IndependentRunner if name=='independent-83' else FunctionalSchedule
  runner=cls(model,order,[1.,2/3,3/4,5/6]);info={}
  if run is not None:
   ck=torch.load(ROOT/run/'best.pt',map_location='cpu',weights_only=False);info={'selected_step':ck['step']}
   if name=='independent-83':
    with torch.no_grad():
     for i,layer in enumerate(model.backbone.layers):
      m=layer.mixer;layout=runner.layouts[5/6][i];prefix=f'backbone.layers.{i}.mixer.';s=ck['trainable']
      m.in_proj.a.copy_(s[prefix+'in_proj.a']);m.in_proj.b.zero_();m.in_proj.b.index_copy_(0,layout['inrows'],s[prefix+'in_proj.b'].to('cuda'))
      m.out_proj.a.zero_();m.out_proj.a.index_copy_(1,layout['features'],s[prefix+'out_proj.a'].to('cuda'));m.out_proj.b.copy_(s[prefix+'out_proj.b'])
    # Mapping is independently checked against the previously accepted physical adapter.
    reference,_=load_candidate(teacher,order,run,cfg);probe=torch.tensor(docs[0]['tokens'][:65],device='cuda')[None]
    yy,_=runner(probe,[(65,5/6)]);assert_close(yy,reference(probe).logits,TOL);del reference,probe,yy
   else:restore_trainable(model,ck['trainable'])
  model.requires_grad_(False)
  for r in docs:
   guard.check();ids=torch.tensor(r['tokens'][:513],device='cuda')[None];yy,final_full=runner(ids,[(513,1.)]);native=teacher(ids).logits if name=='independent-83' else model(ids).logits
   assert_close(yy,native,TOL);del native
   original=teacher(ids).logits;full_loss=scores(yy,ids);teacher_loss=scores(original,ids);prefix_y,prefix_state=runner.chunk(ids[:,:128],1.)
   for width,gap in ((5/6,32),(5/6,192),(3/4,128)):
    yg,at_gap=runner.chunk(ids[:,128:128+gap],width,prefix_state);yp,final=runner.chunk(ids[:,128+gap:],1.,at_gap)
    actual=torch.cat((prefix_y,yg,yp),1);loss=scores(actual,ids);_,full_gap=runner(ids[:,:128+gap],[(128+gap,1.)]);begin=128+gap
    static,_=runner(ids,[(513,width)]);static_loss=scores(static,ids)
    logp=actual[:,begin:begin+32].log_softmax(-1);q=yy[:,begin:begin+32].log_softmax(-1);kl=(q.exp()*(q-logp)).sum(-1)
    records.append({'id':r['id'],'input_sha256':hashlib.sha256(json.dumps(ids[0].tolist(),separators=(',',':')).encode()).hexdigest(),
     'strategy':name,'width':width,'gap':gap,**info,'full_nll':full_loss.cpu().tolist(),'teacher_nll':teacher_loss.cpu().tolist(),'static_nll':static_loss.cpu().tolist(),
     'gap_nll':loss[128:begin].cpu().tolist(),'own_full_gap_nll':full_loss[128:begin].cpu().tolist(),'teacher_gap_nll':teacher_loss[128:begin].cpu().tolist(),
     'post_nll':loss[begin:begin+128].cpu().tolist(),'own_full_post_nll':full_loss[begin:begin+128].cpu().tolist(),
     'teacher_post_nll':teacher_loss[begin:begin+128].cpu().tolist(),'post_kl_own_full':kl[0].cpu().tolist(),
     'gap_state':state_errors(at_gap,full_gap),'final_state':state_errors(final,final_full)})
   write(out/'rows.json',records)
  for r in recall:
   guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];full,_=runner(ids,[(ids.shape[1],1.)]);actual,_=runner(ids,[(512,1.),(128,5/6),(ids.shape[1]-640,1.)])
   label=r['target_token'];tasks.append({'id':r['id'],'family_id':r['family_id'],'strategy':name,'target_token':label,
    'full_correct':int(full[0,-1].argmax())==label,'actual_correct':int(actual[0,-1].argmax())==label,
    'full_probability':float(full[0,-1].softmax(-1)[label]),'actual_probability':float(actual[0,-1].softmax(-1)[label])})
  write(out/'recall.json',tasks);print(name,'PASS',flush=True);del model,runner;torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS','documents':32,'recall_families':32,'strategies':sorted({r['strategy'] for r in records}),
  'scope':'Frozen 130M pilot. Own trained Full vs history and original teacher vs quality separated. Known input; greedy recall first token. Functional diagnostic runtime is NOT deployed latency.'});seal(out)
if __name__=='__main__':main()
