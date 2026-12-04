"""Localize BF16 path differences; failures do not authorize BF16 performance."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(Path(__file__).parent)]
from training import load_model,orders,physical
from gate import compare
from elastic_mamba2_head_block import ElasticMamba2HeadBlock
from phase3b0r_gate import setup
from phase3b0_run import CAL,TOL
from review_provenance import capture,write,seal

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
 cfg=json.loads((ROOT/'research/phase3d/config.json').read_text());setup(cfg,cfg['model'])
 out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
 write(out/'provenance.json',capture({**cfg,**vars(a)},['research/phase3d/config.json','research/phase3d/TRAINING_PROTOCOL.md',
 'research/phase3d/training.py','research/phase3d/gate.py','research/phase3d/bf16_diagnostic.py',cfg['data']+'/calibration.jsonl',CAL[cfg['model']]],models=[cfg['model']]))
 model=load_model(cfg['model']).to(torch.bfloat16);order=orders(cfg['model']);hidden={}
 hooks=[model.backbone.layers[i].mixer.register_forward_pre_hook(lambda m,args,i=i:hidden.update({i:args[0].detach().clone()})) for i in (0,12,23)]
 row=json.loads((ROOT/cfg['data']/'calibration.jsonl').read_text().splitlines()[0]);ids=torch.tensor(row['tokens'][:17],device='cuda')[None]
 model(ids)
 for h in hooks:h.remove()
 records=[]
 for fraction in (.5,5/6):
  compact,selection=physical(model,order,fraction)
  for i in hidden:
   original=model.backbone.layers[i].mixer;small=compact.backbone.layers[i].mixer;logical=ElasticMamba2HeadBlock(original)
   x=hidden[i][:,-1:].contiguous();heads=torch.tensor(selection[i],device='cuda')
   z,xx,b,c,dt,features=logical._project(x,heads)
   wanted=torch.cat([z,xx.index_select(-1,features),b,c,dt],-1);actual=small.in_proj(x)
   cv,ss=logical.allocate_inference_cache(1,20);cc,sc=small.allocate_inference_cache(1,20)
   cv.zero_();ss.zero_();yl=logical.step(x,cv,ss,heads)
   yp,_,_=small.step(x,cc,sc)
   feature=torch.tensor([h*original.headdim+j for h in selection[i] for j in range(original.headdim)]+list(range(original.d_ssm,original.d_ssm+2*original.ngroups*original.d_state)),device='cuda')
   records.append({'fraction':fraction,'layer':i,'projection':compare(actual,wanted,TOL),'output':compare(yp,yl,TOL),
     'conv':compare(cc,cv.index_select(1,feature),TOL),'ssm':compare(sc,ss.index_select(1,heads),TOL),
     'dtype':'bfloat16','scope':'Same local input, zero initial cache, one CUDA step. Not whole-model acceptance.'})
 write(out/'rows.json',records);write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','rows':len(records),
  'strict_component_failures':sum(not all(r[k]['pass'] for k in ('projection','output','conv','ssm')) for r in records),
  'bf16_narrow_performance_accepted':False});seal(out)

if __name__=='__main__':main()
