"""Reproduce prior whole-model BF16 mismatch and locate first divergent layer."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders
from gate import compare
from phase3b0r_gate import setup,width_plan
from phase3b0r_packed import attach,pack_model,narrow_cache
from phase3a_dynamic import Session,make_plan
from phase3b0_run import CAL,TOL
from review_provenance import capture,write,seal

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--materialize-update',action='store_true');a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model'])
 data='results/phase3b0/data-v2/wiki-discovery.jsonl';out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/config.json','research/phase3d/TRAINING_PROTOCOL.md',
 'research/phase3d/bf16_trace.py','research/phase3d/training.py','research/phase3d/gate.py',data,CAL[cfg['model']]],models=[cfg['model']]))
 model=load_model(cfg['model']).to(torch.bfloat16);attach(model);order=orders(cfg['model']);full=make_plan(model)
 if a.materialize_update:
  import phase3b0r_packed as packed_module
  original_update=packed_module.selective_state_update
  def update(state,x,dt,A,B,C,D,**kwargs):
   return original_update(state,x,dt.contiguous(),A.contiguous(),B,C,D.contiguous(),**{k:(v.contiguous() if isinstance(v,torch.Tensor) else v) for k,v in kwargs.items()})
  packed_module.selective_state_update=update
 r=json.loads((ROOT/data).read_text().splitlines()[0]);ids=torch.tensor(r['tokens'][:132],device='cuda')[None]
 initial=Session(512,full);initial.feed(model,ids[:,:128]);plan,sel=width_plan(model,order,.5);pack_model(model,sel)
 actual=narrow_cache(model,initial);expected=initial.branch();expected.select(plan)
 records=[]
 for step,token in enumerate(ids[:,128:].split(1,dim=1)):
  traces=[];ys=[]
  for session in (actual,expected):
   trace={};hooks=[]
   for i,layer in enumerate(model.backbone.layers):
    def hook(mod,args,result,i=i):trace[i]=(args[0].detach().clone(),result.detach().clone())
    hooks.append(layer.mixer.register_forward_hook(hook))
   ys.append(session.feed(model,token))
   for h in hooks:h.remove()
   traces.append(trace)
  layers=[]
  for i,layer in enumerate(model.backbone.layers):
   x=traces[1][i][0];m=layer.mixer;z,xx,b,c,dt,features=m._project(x,plan[i].active)
   local=torch.cat((z,xx.index_select(-1,features),b,c,dt),-1);zz,raw,dd=m.packed._project(x);packed=torch.cat((zz,raw,dd),-1)
   layers.append({'layer':i,'input':compare(traces[0][i][0],x,TOL),
    'output':compare(traces[0][i][1],traces[1][i][1],TOL),'same_input_projection':compare(packed,local,TOL),
    'conv':compare(actual.cache[i][0],expected.cache[i][0].index_select(1,m.packed.conv_ids),TOL),
    'ssm':compare(actual.cache[i][1],expected.cache[i][1].index_select(1,m.packed.head_ids),TOL)})
  records.append({'step':step+1,'logits':compare(ys[0],ys[1],TOL),'layers':layers})
 write(out/'rows.json',records);write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','whole_model_strict_pass':all(r['logits']['pass'] for r in records),
 'bf16_narrow_performance_accepted':False,'scope':'Old discovery input reused solely to localize Phase3C BF16 failure; not quality confirmation.'});seal(out)

if __name__=='__main__':main()
