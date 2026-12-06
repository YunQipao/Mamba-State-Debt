"""Equal-budget no-training physical selections. Confirmation requires separate frozen file."""
import argparse,gc,json,time
from common import *
from training import physical
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],required=True);p.add_argument('--inherit-partial');p.add_argument('--reject-strategy',default='');a=p.parse_args()
 root='results/phase3e/importance-v1';data='results/phase3e/data-v2';extra=[root+'/mappings.json',root+'/seal.json',data+f'/wiki-{a.role}.jsonl',data+f'/recall-{a.role}.jsonl']
 if a.inherit_partial:extra += [a.inherit_partial+'/rows.json',a.inherit_partial+'/gates.json',a.inherit_partial+'/provenance.json']
 if a.role=='confirmation':extra+=['research/phase3e/CONFIRMATION_PROTOCOL.md']
 cfg,out=init(a.output,extra);model=load_model(cfg['model']).requires_grad_(False);guard=Guard();mappings=json.loads((ROOT/root/'mappings.json').read_text());records=[];gates=[]
 if a.inherit_partial:
  records=[{**r,'source_run':a.inherit_partial} for r in json.loads((ROOT/a.inherit_partial/'rows.json').read_text())];gates=json.loads((ROOT/a.inherit_partial/'gates.json').read_text())
 completed={r['strategy'] for r in records};rejected=set(filter(None,a.reject_strategy.split(',')))
 docs=rows(data+f'/wiki-{a.role}.jsonl');recall=rows(data+f'/recall-{a.role}.jsonl');started=time.monotonic()
 for name in ['full',*mappings]:
  if name in completed:continue
  if name in rejected:
   gates.append({'strategy':name,'check':'native_scan_step','pass':False,'reason':'Inherited unchanged-threshold failure in original partial discovery log; no quality predictions authorized.'});continue
  guard.check();selection=None if name=='full' else {int(k):v for k,v in mappings[name]['selection'].items()}
  candidate=model if selection is None else physical_selection(model,selection)
  if name=='gradient':
   old,_=physical(model,orders(cfg['model']),5/6);ids=torch.tensor(docs[0]['tokens'][:257],device='cuda')[None]
   gates.append({'check':'old_PhaseD_physical_equivalence','errors':assert_close(candidate(ids).logits,old(ids).logits,TOL)});del old
  # Native prefill vs native step and compact cache shape, one sample, every distinct map.
  ids=torch.tensor(docs[0]['tokens'][:132],device='cuda')[None];cache=InferenceParams(1024,1);pref=candidate(ids[:,:128],inference_params=cache).logits
  cache.seqlen_offset=128;step=candidate(ids[:,128:129],inference_params=cache).logits
  ref=candidate(ids[:,:129]).logits[:,-1:]
  check=errors(step,ref);accepted=bool(torch.allclose(step.float(),ref.float(),atol=TOL['atol'],rtol=TOL['rtol'])) and check['relative_l2']<=TOL['relative_l2']
  gates.append({'strategy':name,'check':'native_scan_step','pass':accepted,'errors':check,'cache_bytes':sum(t.numel()*t.element_size() for pair in cache.key_value_memory_dict.values() for t in pair)})
  if not accepted:
   write(out/'gates.json',gates);del candidate;gc.collect();torch.cuda.empty_cache();continue
  write(out/'gates.json',gates)
  for r in docs+recall:
   guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];logits=candidate(ids).logits
   records.append({'strategy':name,'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'delay':r.get('delay_inserted_tokens'),'input_sha256':r['input_sha256'],**stats(logits,r)})
  if a.role=='discovery':
   # Same prompt, null lookup never appeared among facts. Capability negative control.
   for r in recall[:6]:
    rr={**r,'tokens':r['null_tokens']};y=candidate(torch.tensor(rr['tokens'],device='cuda')[None]).logits
    records.append({'strategy':name,'id':r['id']+'/null','family_id':r['family_id'],'task':'null','delay':r['delay_inserted_tokens'],'input_sha256':r['null_sha256'],**stats(y,rr)})
  write(out/'rows.json',records);print(name,len(records),flush=True)
  if candidate is not model:del candidate
  del cache,ids,step,ref,pref;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTED_CONFIGS' if any(r.get('pass') is False for r in gates) else 'PASS','role':a.role,'rows':len(records),'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'quality_precision':'fp32','training_tokens':0});seal(out)
if __name__=='__main__':main()
