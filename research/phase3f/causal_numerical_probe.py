"""Investigate rejected exact-input block causal control; thresholds unchanged."""
import argparse
from common import *
from phase3b0_block import attach,feed_block
from phase3a_dynamic import Session,make_plan
from mamba_ssm.utils.generation import InferenceParams
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1/memory-discovery.jsonl';cfg,out=init(a.output,[data,'results/phase3f/causal-v1/provenance.json']);native=load_model().requires_grad_(False);m=copy.deepcopy(native);attach(m);plan=make_plan(m);records=[]
 rs=[r for r in rows(data) if r['family_id']=='phase3f/discovery/family11' and r['task']=='digit' and r['delay_inserted_tokens']==128]
 for r in rs:
  ids=torch.tensor(r['tokens'],device='cuda')[None];whole=InferenceParams(4096,1);y=native(ids,inference_params=whole).logits
  for site,boundary in [('facts',r['facts_end']),('prequery',r['query_start'])]:
   b=Session(4096,plan);b.feed(m,ids[:,:boundary]);yb=feed_block(m,b,ids[:,boundary:]);step=InferenceParams(4096,1);native(ids[:,:boundary],inference_params=step);step.seqlen_offset=boundary;ys=[]
   for token in ids[:,boundary:].split(1,1):ys.append(native(token,inference_params=step).logits);step.seqlen_offset+=1
   ys=torch.cat(ys,1)
   records.append({'id':r['id'],'boundary':site,'block_vs_whole_last':compare(yb[-1],y[0,-1],TOL),'step_vs_whole_last':compare(ys[0,-1],y[0,-1],TOL),'block_vs_step_all_suffix':compare(yb,ys[0],TOL),'block_cache':[{'layer':i,'conv':compare(v[0],whole.key_value_memory_dict[i][0],TOL),'ssm':compare(v[1],whole.key_value_memory_dict[i][1],TOL)} for i,v in b.cache.items()],'step_cache':[{'layer':i,'conv':compare(v[0],whole.key_value_memory_dict[i][0],TOL),'ssm':compare(v[1],whole.key_value_memory_dict[i][1],TOL)} for i,v in step.key_value_memory_dict.items()]});write(out/'rows.json',records)
 write(out/'summary.json',{'status':'DIAGNOSTIC_COMPLETE','scope':'Rejected same digit/family11 inputs only; Full Native whole, Native prefix+step and accepted block prefix+scan. No quality/saliency result authorized by diagnosis.'});seal(out)
if __name__=='__main__':main()
