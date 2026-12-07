"""Full Eq7 leave-layer-out SPAR-R probe:256 prompts, rank8, base64/112, fixed k6."""
import argparse,gc
from common import *
from selection import calibration
from state_runtime import *
from static import state_gate

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--average-rank',type=int,choices=[64,112],default=64);p.add_argument('--basis-key',choices=['q','q_dt'],default='q_dt');a=p.parse_args();data='results/phase3g/probe-data-v1/lambada.jsonl';cfg,out=init(a.output,[data,'results/phase3g/probe-data-v1/seal.json','results/phase3g/calibration-v1/bases.pt','results/phase3g/validation-v2/seal.json']);assert json.loads((ROOT/'results/phase3g/validation-v2/summary.json').read_text())['status']=='PASS';master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);base=calibration();full=make_tiers(model);qs=[q.to('cuda') for q in base[a.basis_key]];guard=Guard();records=[];accuracies={};gates=[];cal=rows('results/phase3g/data-v2/language-calibration.jsonl')[0]
 for layer in [-1,*range(24)]:
  tiers=[t.share_q(nn.functional.pad(q[:,:8 if i==layer else a.average_rank],(0,120 if i==layer else 128-a.average_rank))) for i,(t,q) in enumerate(zip(full,qs))];gate=state_gate(model,tiers,cal);gates.append({'layer':layer,**gate});write(out/'gates.json',gates);assert gate['pass'],'Padded SPAR probe gate rejected; do not select from invalid states'
  correct=0
  for r in rows(data):
   guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];s=StateSession(tiers);y=s.feed(model,ids);gen=[]
   for j in range(len(r['target'])):
    token=y[:,-1].argmax(-1)[:,None];gen.append(token.item())
    if j+1<len(r['target']):y=s.feed(model,token)
   hit=int(gen==r['target']);correct+=hit;records.append({'layer':layer,'id':r['id'],'correct':hit,'generated':gen,'target':r['target']})
  accuracies[str(layer)]=correct/256;write(out/'rows.json',records);print('retrieval probe',layer,correct,flush=True)
 sensitivity=[accuracies['-1']-accuracies[str(i)] for i in range(24)];protected=sorted(range(24),key=lambda i:(-sensitivity[i],i))[:6];write(out/'summary.json',{'status':'PASS','basis_key':a.basis_key,'average_rank':a.average_rank,'probe_rank':8,'probe_samples':256,'accuracies':accuracies,'sensitivity':sensitivity,'protected_layers':protected,'scope':'Paper Eq7 and fixed k6/rp8/full-word256 probe; new prompts. Exact retained-subspace quality with padded128 physical state; no compact performance claim. No confirmation selection.'});seal(out)
if __name__=='__main__':main()
