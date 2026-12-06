"""Controlled SAME post-norm readout intervention across objectives and delays."""
import argparse,time
from common import *
from gate import compare
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],default='discovery');a=p.parse_args();data='results/phase3e/data-v2';cfg,out=init(a.output,[data+f'/wiki-{a.role}.jsonl',data+f'/recall-{a.role}.jsonl','results/phase3e/importance-v1/scores.json']+(['research/phase3e/CONFIRMATION_PROTOCOL.md'] if a.role=='confirmation' else []));model=load_model(cfg['model']).requires_grad_(False);guard=Guard();gates=[torch.ones(24,device='cuda') for _ in range(24)];mode={'trajectory':False};hooks=[]
 for i,l in enumerate(model.backbone.layers):
  def hook(module,args,i=i):
   x=args[0];g=gates[i].repeat_interleave(64)
   if mode['trajectory']:
    mask=torch.ones(x.shape[1],1536,device=x.device,dtype=x.dtype);mask[384:416]=g;return (x*mask,)
   return (x*g,)
  hooks.append(l.mixer.out_proj.register_forward_pre_hook(hook))
 samples=rows(data+f'/wiki-{a.role}.jsonl')+rows(data+f'/recall-{a.role}.jsonl');base={};records=[]
 with torch.no_grad():
  for r in samples:
   guard.check();y=model(torch.tensor(r['tokens'],device='cuda')[None]).logits;base[r['id']]=stats(y,r)
 score=json.loads((ROOT/'results/phase3e/importance-v1/scores.json').read_text());order=orders(cfg['model']);interventions=[]
 for i in range(24):interventions.append((f'layer{i}-gradient-bottom4',i,order[i][-4:]))
 for i in (0,4,8,12,18,23):
  lang=sorted(range(24),key=lambda h:score['language'][i][h]);mem=sorted(range(24),key=lambda h:score['memory'][i][h]);contrast=sorted(range(24),key=lambda h:mem.index(h)-lang.index(h))
  interventions.extend([(f'layer{i}-memory_high_language_low',i,contrast[-2:]),(f'layer{i}-language_high_memory_low',i,contrast[:2])])
 if a.role=='confirmation':interventions=[r for r in interventions if r[1] in (0,12) and 'bottom4' not in r[0]]
 started=time.monotonic()
 for name,layer,heads in interventions:
  gates[layer][heads]=0;mode['trajectory']=False
  for r in samples:
   guard.check();y=model(torch.tensor(r['tokens'],device='cuda')[None]).logits;records.append({'intervention':name,'layer':layer,'heads':heads,'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'delay':r.get('delay_inserted_tokens'),'full':base[r['id']],**stats(y,r)})
  # Readout is removed only during gap; local Conv/SSM remain maintained (Shadow semantics).
  mode['trajectory']=True
  for r in (samples[:8] if a.role=='discovery' else []):
   ids=torch.tensor(r['tokens'],device='cuda')[None];whole=model(ids).logits[0].float();y=whole[416:424];loss=float(nn.functional.cross_entropy(y,ids[0,417:425]));gap_loss=float(nn.functional.cross_entropy(whole[384:416],ids[0,385:417]));gates[layer][heads]=1;full_y=model(ids).logits[0].float();ref=full_y[416:424];full_loss=float(nn.functional.cross_entropy(ref,ids[0,417:425]));full_gap_loss=float(nn.functional.cross_entropy(full_y[384:416],ids[0,385:417]));gates[layer][heads]=0
   records.append({'intervention':name,'layer':layer,'heads':heads,'id':r['id'],'family_id':r['id'],'task':'trajectory_shadow','gap_nll':gap_loss,'full_gap_nll':full_gap_loss,'gap_delta_nll':gap_loss-full_gap_loss,'post_w8_nll':loss,'full_post_w8_nll':full_loss,'delta_nll':loss-full_loss,'prefix':384,'gap':32})
  gates[layer][heads]=1;mode['trajectory']=False;write(out/'rows.json',records);print(name,len(records),flush=True)
 for h in hooks:h.remove()
 write(out/'summary.json',{'status':'PASS','rows':len(records),'interventions':len(interventions),'seconds':time.monotonic()-started,'scope':'Exploratory causal post-norm readout gates, SAME head group across language and three recall delays. Trajectory uses readout-only gap suppression/Shadow, not Freeze or physical pruning.'});seal(out)
if __name__=='__main__':main()
