"""Same two local interventions separately and jointly; non-additivity, not a new model."""
import argparse
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2';cfg,out=init(a.output,[data+'/wiki-discovery.jsonl',data+'/recall-discovery.jsonl','results/phase3e/ablations-discovery-v1/seal.json']);model=load_model(cfg['model']).requires_grad_(False);order=orders(cfg['model']);guard=Guard();gates=[torch.ones(24,device='cuda') for _ in range(24)];hooks=[]
 for i,l in enumerate(model.backbone.layers):hooks.append(l.mixer.out_proj.register_forward_pre_hook(lambda m,args,i=i:(args[0]*gates[i].repeat_interleave(64),)))
 records=[]
 for pair in ((0,12),(4,18),(8,23)):
  for i in pair:gates[i][order[i][-4:]]=0
  for r in rows(data+'/wiki-discovery.jsonl')+rows(data+'/recall-discovery.jsonl'):
   guard.check();y=model(torch.tensor(r['tokens'],device='cuda')[None]).logits;records.append({'layers':pair,'heads':{i:order[i][-4:] for i in pair},'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'delay':r.get('delay_inserted_tokens'),**stats(y,r)})
  for i in pair:gates[i].fill_(1)
 for h in hooks:h.remove()
 write(out/'rows.json',records);write(out/'summary.json',{'status':'PASS','rows':len(records),'scope':'Three predefined layer pairs, SAME post-norm readout gates as single-layer ablations. Discovery only; compare union effect with sum of constituent effects.'});seal(out)
if __name__=='__main__':main()
