"""All predeclared auxiliary seeds; no seed selection or additional tuning."""
import argparse,gc
from common import *
from training import add_adapters,restore_trainable,merge
from selection import head_selection
from quality import gate_native
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2';names=[f'aux-{s}-{o}-{seed}' for seed in (1207094,1207095) for o in ('lm','mixed-total','mixed-language') for s in ('gradient','joint')];runmap=json.loads((ROOT/'research/phase3g/AUXILIARY_RUN_MAP.json').read_text())['logical_to_actual'];extras=['research/phase3g/AUXILIARY_RUN_MAP.json','results/phase3g/auxiliary-review-v1/summary.json','results/phase3g/auxiliary-review-v1/seal.json','research/phase3g/AUXILIARY_PROTOCOL.md',data+'/language-confirmation.jsonl',data+'/memory-confirmation.jsonl',data+'/lambada-confirmation.jsonl',data+'/language-calibration.jsonl','results/phase3g/confirmation-static-v1/seal.json'];rejected=json.loads((ROOT/'results/phase3g/auxiliary-review-v1/summary.json').read_text())['rejected_runs'];extras += [f'results/phase3g/{runmap.get(n,n)}/{f}' for n in names for f in (('provenance.json','best.pt') if n in rejected else ('seal.json','best.pt'))];cfg,out=init(a.output,extras,spec={'seeds':[1207094,1207095],'selection':'Natural validation only; every successful predeclared model evaluated','confirmatory_scope':'Secondary empirical static training; full-chain gradient boundary remains unresolved'});master=load_model(cfg['model']).requires_grad_(False);docs=rows(data+'/language-confirmation.jsonl');mem=[r for r in rows(data+'/memory-confirmation.jsonl') if r['facts']==4 and r['delay']==128];cal=rows(data+'/language-calibration.jsonl')[0];records=[];gates=[];guard=Guard()
 for name in names:
  root=ROOT/'results/phase3g'/runmap.get(name,name)
  if name in rejected:gates.append({'model':name,'pass':False,'reason':'Original completed training rejected by merge gate; review companion, no retraining or replacement'});write(out/'gates.json',gates);continue
  summary=json.loads((root/'summary.json').read_text())
  if summary['status']!='PASS':gates.append({'model':name,'pass':False,'reason':'Training merge/inference gate rejected'});continue
  ck=torch.load(root/'best.pt',map_location='cpu',weights_only=False);assert ck['selection']==head_selection(ck['structure'],20);m=physical_selection(master,ck['selection']);add_adapters(m,8,16);restore_trainable(m,ck['trainable']);merge(m);m.requires_grad_(False);g=gate_native(m,cal);gates.append({'model':name,**g});write(out/'gates.json',gates)
  if g['pass']:
   for r in docs+mem:
    guard.check();y=m(torch.tensor(r['tokens'],device='cuda')[None]).logits;records.append({'model':name,**{k:r[k] for k in ('id','family_id','task','facts','delay','input_sha256') if k in r},**stats(y,r)})
   for r in rows(data+'/lambada-confirmation.jsonl'):
    guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];c=InferenceParams(4096,1);y=m(ids,inference_params=c).logits;c.seqlen_offset=ids.shape[1];generated=[]
    for j in range(len(r['target'])):
     token=y[:,-1].argmax(-1)[:,None];generated.append(token.item())
     if j+1<len(r['target']):y=m(token,inference_params=c).logits;c.seqlen_offset+=1
    records.append({'model':name,'id':r['id'],'family_id':r['family_id'],'task':'lambada','correct':int(generated==r['target']),'generated':generated,'target':r['target']})
  write(out/'rows.json',records);print(name,g['pass'],len(records),flush=True);del m;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','models':names,'rows':len(records),'scope':'All two-seed static auxiliary models; fixed-language variant uses50% more optimization. No new algorithm, dynamic training or broad seed-population claim.'});seal(out)
if __name__=='__main__':main()
