"""Companion acceptance of BOTH original paired trajectories; no effect rerun."""
import argparse,gc
from common import *
from quality import load_trained
from mamba_ssm.utils.generation import InferenceParams
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1/memory-discovery.jsonl';names=['gradient','joint','train-C-gradient-memory','train-D-joint-memory'];cfg,out=init(a.output,[data,'results/phase3f/trained-storage-v1/seal.json']+[f'results/phase3f/{n}/best.pt' for n in names if n.startswith('train-')],spec={'scope':'Additional clean AND corrupt Native no-op/cache checks on original trained-storage pairs, no intervention effect rerun'});master=load_model().requires_grad_(False);raw=[r for r in rows(data) if r['delay_inserted_tokens']==128];families=sorted({r['family_id'] for r in raw})[:4];records=[];guard=Guard()
 for name in names:
  st='gradient' if 'gradient' in name else 'joint';m=load_trained(master,name) if name.startswith('train-') else candidate(master,st)
  for task in ('color','digit'):
   for fam in families:
    rr=sorted([r for r in raw if r['family_id']==fam and r['task']==task],key=lambda r:r['id'])
    for variant,r in enumerate(rr):
     guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];boundary=r['query_start'];full=InferenceParams(4096,1);truth=m(ids,inference_params=full).logits[0,-1];step=InferenceParams(4096,1);m(ids[:,:boundary],inference_params=step);step.seqlen_offset=boundary
     for t in ids[:,boundary:].split(1,1):actual=m(t,inference_params=step).logits[0,-1];step.seqlen_offset+=1
     checks=[compare(actual,truth,TOL)]+[compare(t,full.key_value_memory_dict[i][j],TOL) for i,pair in step.key_value_memory_dict.items() for j,t in enumerate(pair)];records.append({'model':name,'task':task,'family_id':fam,'variant':variant,'id':r['id'],'pass':all(c['pass'] for c in checks),'checks':checks});write(out/'rows.json',records);del full,step
  del m;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','checks':len(records),'passed':sum(r['pass'] for r in records),'scope':'Reject original trained-storage family unless BOTH trajectories pass; all original effect records remain immutable. No threshold relaxation.'});seal(out)
if __name__=='__main__':main()
