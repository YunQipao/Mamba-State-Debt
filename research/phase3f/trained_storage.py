"""Limited training-path state dependence, same original common Heads, no learned score."""
import argparse,gc
from common import *
from quality import load_trained,gate_native
from mamba_ssm.utils.generation import InferenceParams
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1';names=['gradient','joint','train-C-gradient-memory','train-D-joint-memory'];extra=[data+'/memory-discovery.jsonl',data+'/language-calibration.jsonl','results/phase3e/importance-v1/scores.json']+[f'results/phase3f/{n}/best.pt' for n in names if n.startswith('train-')];cfg,out=init(a.output,extra);master=load_model().requires_grad_(False);guard=Guard();raw=[r for r in rows(data+'/memory-discovery.jsonl') if r['delay_inserted_tokens']==128];families=sorted({r['family_id'] for r in raw})[:4];records=[];checks=[];rejections=[];score=json.loads((ROOT/'results/phase3e/importance-v1/scores.json').read_text());common={i:sorted(set(selection('gradient')[i])&set(selection('joint')[i]),key=lambda h:(-score['memory'][i][h],h))[:2] for i in (0,12,23)}
 for name in names:
  st='gradient' if 'gradient' in name else 'joint';selected=selection(st);m=load_trained(master,name) if name.startswith('train-') else candidate(master,st);g=gate_native(m,rows(data+'/language-calibration.jsonl')[0]);checks.append({'model':name,'gate':g});assert g['pass']
  for task in ('color','digit'):
   for fam in families:
    rr=sorted([r for r in raw if r['family_id']==fam and r['task']==task],key=lambda x:x['id']);clean,bad=rr;boundary=clean['query_start'];assert boundary==bad['query_start'];ci=torch.tensor(clean['tokens'],device='cuda')[None];bi=torch.tensor(bad['tokens'],device='cuda')[None];states=[]
    for ids in (ci,bi):
     c=InferenceParams(4096,1);m(ids[:,:boundary],inference_params=c);c.seqlen_offset=boundary;states.append(c)
    def run(state):
     ys=None
     for t in bi[:,boundary:].split(1,1):ys=m(t,inference_params=state).logits[0,-1];state.seqlen_offset+=1
     return ys
    def branch(cache):
     c=InferenceParams(4096,1);c.seqlen_offset=boundary;c.key_value_memory_dict={i:tuple(t.clone() for t in pair) for i,pair in cache.key_value_memory_dict.items()};return c
    def metric(y):
     p=y.float().log_softmax(-1);return {'probability':float(p[clean['target_token']].exp()),'logit_contrast':float(p[clean['target_token']]-p[bad['target_token']])}
    target=m(ci).logits[0,-1];corrupted=m(bi).logits[0,-1];check=compare(run(branch(states[0])),target,TOL)
    if not check['pass']:
     rejections.append({'model':name,'task':task,'family_id':fam,'gate':check});write(out/'rejections.json',rejections);continue
    checks.append({'model':name,'id':clean['id'],'all_state_positive':check});records.append({'model':name,'task':task,'family_id':fam,'role':'baseline','clean':metric(target),'corrupt':metric(corrupted)})
    for layer in (0,12,23):
     original=common[layer];local=[selected[layer].index(h) for h in original];assert len(local)==2
     for comp in ('ssm','conv','both'):
      guard.check();b=branch(states[1])
      if comp in ('ssm','both'):b.key_value_memory_dict[layer][1][:,local]=states[0].key_value_memory_dict[layer][1][:,local]
      if comp in ('conv','both'):
       idx=torch.tensor([h*64+j for h in local for j in range(64)],device='cuda');b.key_value_memory_dict[layer][0].index_copy_(1,idx,states[0].key_value_memory_dict[layer][0].index_select(1,idx))
      y=run(b);records.append({'model':name,'task':task,'family_id':fam,'role':'storage','layer':layer,'component':comp,'original_heads':original,'local_heads':local,'clean':metric(target),'corrupt':metric(corrupted),**metric(y)})
  write(out/'rows.json',records);write(out/'checks.json',checks);print(name,len(records),flush=True);del m;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTIONS' if rejections else 'PASS','rejections':rejections,'families_per_task':4,'models':names,'scope':'Exploratory common original2Head prequery storage patches before/after static mixed training. Same intervention budget within this probe; not causal confirmation or all storage/transmission pathway discovery. All donor clean states Oracle.'});seal(out)
if __name__=='__main__':main()
