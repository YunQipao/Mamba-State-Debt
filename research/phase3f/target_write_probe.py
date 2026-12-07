"""Small target-fact-value transmission control, distinct from all-facts-end probes."""
import argparse,gc
from common import *
from quality import gate_native

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3f/data-v1';sp='results/phase3e/importance-v1/scores.json';cfg,out=init(a.output,[data+'/memory-discovery.jsonl',data+'/language-calibration.jsonl',sp]);m=load_model().requires_grad_(False);g=gate_native(m,rows(data+'/language-calibration.jsonl')[0]);assert g['pass'];write(out/'gate.json',g);raw=[r for r in rows(data+'/memory-discovery.jsonl') if r['delay_inserted_tokens']==128];fam=sorted({r['family_id'] for r in raw})[:4];score=json.loads((ROOT/sp).read_text());groups=[]
 for i in (0,12,23):
  a=sorted(range(24),key=lambda h:score['language'][i][h]);b=sorted(range(24),key=lambda h:score['memory'][i][h]);o=sorted(range(24),key=lambda h:b.index(h)-a.index(h));groups += [(i,'query-high',o[-2:]),(i,'language-high',o[:2])]
 records=[];guard=Guard()
 for task in ('color','digit'):
  for family in fam:
   clean,bad=sorted([r for r in raw if r['task']==task and r['family_id']==family],key=lambda r:r['id']);ci=torch.tensor(clean['tokens'],device='cuda')[None];bi=torch.tensor(bad['tokens'],device='cuda')[None];loc=[j for j,t in enumerate(clean['tokens'][:clean['facts_end']]) if t==clean['target_token']];assert len(loc)==1,'Do not guess target-fact offset';pos=loc[0];capture={};hooks=[m.backbone.layers[i].mixer.out_proj.register_forward_pre_hook(lambda mod,args,i=i:capture.update({i:args[0].detach().clone()})) for i in (0,12,23)];cy=m(ci).logits[0,-1]
   for h in hooks:h.remove()
   by=m(bi).logits[0,-1];base=float(by.float().softmax(-1)[clean['target_token']]);cp=float(cy.float().softmax(-1)[clean['target_token']])
   for layer,group,heads in groups:
    idx=torch.tensor([h*64+j for h in heads for j in range(64)],device='cuda')
    for site,position in [('target-value',pos),('irrelevant-before-facts',0)]:
     norms=[]
     for kind in ('clean-patch','norm-matched-random'):
      guard.check()
      def patch(mod,args):
       x=args[0].clone();delta=capture[layer][:,position,idx]-x[:,position,idx];norm=delta.float().norm()
       if kind=='norm-matched-random':
        gen=torch.Generator(device='cuda').manual_seed(cfg['seed']+1000*layer+position+len(records));v=torch.randn(delta.shape,generator=gen,device='cuda');delta=v*(norm/v.norm().clamp_min(1e-12))
       norms.append(float(delta.float().norm()));x[:,position,idx]+=delta;return (x,)
      h=m.backbone.layers[layer].mixer.out_proj.register_forward_pre_hook(patch);y=m(bi).logits[0,-1];h.remove();prob=float(y.float().softmax(-1)[clean['target_token']]);records.append({'task':task,'family_id':family,'layer':layer,'group':group,'heads':heads,'site':site,'position':position,'kind':kind,'target_probability':prob,'gain':prob-base,'clean_probability':cp,'corrupt_probability':base,'patch_values':128,'realized_delta_l2':norms[-1]})
     assert abs(norms[0]-norms[1])<=1e-5*max(1,norms[0])
   write(out/'rows.json',records);print(task,family,len(records),flush=True);gc.collect()
 write(out/'summary.json',{'status':'PASS','families_per_task':4,'scope':'Fixed target-value and irrelevant pre-fact sites,2Heads, strength1, norm-matched random directions. All clean donor data Oracle. Small exploration, not new causal confirmation or first activation patching.'});seal(out)
if __name__=='__main__':main()
