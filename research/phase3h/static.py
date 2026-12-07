"""Fixed G strong baselines on independent H documents/families with compact state."""
import argparse
from hcommon import *
from h_runtime import *
from selection import resident
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],required=True);p.add_argument('--candidates',nargs='+',default=['full','ghost2-112','bass-112','sparr-112','sparfull-112']);a=p.parse_args();data=CFG['data'];extra=[data+f'/{kind}-{a.role}.jsonl' for kind in ('language','memory')]+['results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json','results/phase3g/ghost2-calibration-v1/mappings.json','results/phase3h/validation-workspace-v1/seal.json']
 if a.role=='confirmation':extra+=['research/phase3h/CONFIRMATION_LOCK.json']
 cfg,out=init(a.output,extra,spec={'role':a.role,'candidates':a.candidates});master=load_model(cfg['model']).requires_grad_(False);source=rows(data+f'/language-{a.role}.jsonl')+rows(data+f'/memory-{a.role}.jsonl');records=[];layouts=[];guard=Guard();vg=json.loads((ROOT/'results/phase3h/validation-workspace-v1/gates.json').read_text());required={'identity_native_full','bass-112_compact_padding_scan_step','sparr-112_compact_padding_scan_step','sparfull-112_compact_padding_scan_step','wrong_state_index','omitted_conv_history'};assert required<={g['test'] for g in vg if g['pass']},'Relevant static compact or Native gate failed; segmented dynamic gate remains separately recorded'
 for name in a.candidates:
  model,tiers,padded,description=compact_build(master,name);cache=0
  for r in source:
   guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None]
   if tiers is None:
    nc=InferenceParams(4096,1);y=model(ids,inference_params=nc).logits
    if not cache:cache=sum(t.numel()*t.element_size() for pair in nc.key_value_memory_dict.values() for t in pair)
   else:
    s=StateSession(tiers);y=s.feed(model,ids)
    if not cache:cache=cache_bytes(s)
   result=stats(y,r)
   if r['task']!='wiki':
    v=y[0,-1].float();result['logit_contrast']=float(v[r['target_token']]-v[r['counterfactual_token']])
   records.append({'id':r['id'],'family_id':r.get('family_id',r['id']),'variant':r.get('variant'), 'task':r['task'],'candidate':name,**result})
   if a.role=='discovery' and name=='full' and r['task']!='wiki':
    null=master(torch.tensor(r['null_tokens'],device='cuda')[None]).logits;records.append({'id':r['id'],'family_id':r['family_id'],'task':r['task'],'variant':r['variant'],'candidate':'full-null',**stats(null,r)})
  layouts.append({'candidate':name,'cache_bytes_batch1':cache,'model_and_used_tier_storage_bytes':resident(model,tiers),'basis_bytes':sum(t.q.numel()*t.q.element_size() for t in (tiers or []) if t.q is not None),'description':description});write(out/'rows.json',records);write(out/'layouts.json',layouts);print(name,len(records),flush=True);del model,tiers,padded;gc.collect();torch.cuda.empty_cache()
 finish(out,{'status':'PASS','rows':len(records),'role':a.role,'scope':'Fixed G mappings, no reselection; compact physical state with Full Conv and basis charged. No performance claims from tensor bytes.'})
if __name__=='__main__':main()
