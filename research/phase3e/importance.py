"""Same readout-gate intervention across language/query objectives, with per-unit evidence."""
import argparse,gc,json,time
from common import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
 data='results/phase3e/data-v2';cfg,out=init(a.output,[data+'/wiki-calibration.jsonl',data+'/recall-calibration.jsonl',data+'/seal.json'])
 model=load_model(cfg['model']).requires_grad_(False);torch.set_grad_enabled(True);guard=Guard();gates=[];hooks=[];features={};base=orders(cfg['model'])
 for i,l in enumerate(model.backbone.layers):
  m=l.mixer;g=torch.ones(m.nheads,device='cuda',requires_grad=True);gates.append(g)
  def hook(module,args,i=i,g=g,hd=m.headdim):
   x=args[0];z=x.reshape(*x.shape[:-1],g.numel(),hd)
   features[i]=z.detach().float().square().mean(dim=tuple(range(z.ndim-2))+(z.ndim-1,)).cpu().tolist()
   return (x*g.repeat_interleave(hd),)
  hooks.append(m.out_proj.register_forward_pre_hook(hook))
 records=[];started=time.monotonic()
 for kind in ('wiki','recall'):
  sample=rows(data+f'/{kind}-calibration.jsonl')
  for r in sample:
   guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];logits=model(ids).logits
   loss=nn.functional.cross_entropy(logits[0,:-1].float(),ids[0,1:]) if kind=='wiki' else -logits[0,-1].float().log_softmax(-1)[r['target_token']]
   grad=torch.autograd.grad(loss,gates)
   records.append({'id':r['id'],'family_id':r.get('family_id',r['id']),'task':kind,'delay':r.get('delay_inserted_tokens'),'input_sha256':r['input_sha256'],'loss':float(loss),'metrics':stats(logits.detach(),r),'deletion_derivative':[(-g).detach().cpu().tolist() for g in grad],'readout_energy':[features[i] for i in range(len(gates))]})
   del logits,loss,grad
   if len(records)%8==0:write(out/'rows.json',records);print('calibration',len(records),flush=True)
 for h in hooks:h.remove()
 import numpy as np
 def score(kind,key='deletion_derivative'):
  values=np.asarray([r[key] for r in records if r['task']==kind]);return values.mean(0)
 lang=score('wiki');memory=score('recall');energy=score('wiki','readout_energy')
 def rank(s):return [sorted(range(24),key=lambda h:(-s[i,h],base[i].index(h))) for i in range(24)]
 def joint(s,t):
  sr=rank(s);tr=rank(t);return rank(np.array([[-sr[i].index(h)-tr[i].index(h) for h in range(24)] for i in range(24)]))
 lang=np.maximum(lang,0);memory=np.maximum(memory,0)
 lang_anchor=sorted(range(24),key=lambda i:(-lang[i].sum(),i))[:8];mem_anchor=sorted(range(24),key=lambda i:(-memory[i].sum(),i))[:8]
 mappings={}
 for name,rankings,anchor in [('gradient',base,[]),('gradient_anchor',base,lang_anchor),('gradient_legacy_anchor',base,[0,1,5,15,20,21,22,23]),('memory',rank(memory),[]),('memory_anchor',rank(memory),mem_anchor),('joint',joint(lang,memory),[]),('energy_proxy',rank(energy),[])]:
  counts=[24 if i in anchor else 18 for i in range(24)] if anchor else [20]*24
  mappings[name]={'orders':rankings,'counts':counts,'anchors':anchor,'selection':{i:sorted(rankings[i][:counts[i]]) for i in range(24)}}
 for seed in (0,1,2):
  ranks=[torch.randperm(24,generator=torch.Generator().manual_seed(cfg['seed']+seed*100+i)).tolist() for i in range(24)]
  mappings['random'+str(seed)]={'orders':ranks,'counts':[20]*24,'anchors':[],'selection':{i:sorted(ranks[i][:20]) for i in range(24)}}
 assert all(sum(x['counts'])==480 for x in mappings.values())
 write(out/'rows.json',records);write(out/'mappings.json',mappings)
 write(out/'scores.json',{'language':lang.tolist(),'memory':memory.tolist(),'energy':energy.tolist(),'A_log':[l.mixer.A_log.detach().cpu().tolist() for l in model.backbone.layers],'dt_bias':[l.mixer.dt_bias.detach().cpu().tolist() for l in model.backbone.layers]})
 write(out/'summary.json',{'status':'PASS','records':len(records),'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':'Offline first-order post-norm readout-gate deletion scores, not physical-deletion or GHOST official reproduction.'});seal(out)
if __name__=='__main__':main()
