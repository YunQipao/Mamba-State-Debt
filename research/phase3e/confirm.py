"""One-shot frozen independent quality matrix, cached checkpoints, no retuning."""
import argparse,gc,time
from common import *
from training import add_adapters,restore_trainable,merge
from evaluate_static import load_candidate
from ghost_control import state_prune
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2';mp='results/phase3e/mappings-v2/mappings.json';gp='results/phase3e/ghost-calibration-v1/mappings.json';extra=['research/phase3e/CONFIRMATION_PROTOCOL.md','research/phase3e/TRAINING_PROTOCOL.md',mp,gp,'results/phase3e/null-probe-v1/seal.json','results/phase3e/data-audit-v1/seal.json','results/phase3e/lambada-v1/test.jsonl',data+'/wiki-confirmation.jsonl',data+'/recall-confirmation.jsonl','results/phase3e/discovery-v2/gates.json']
 runs=['train-'+x for x in ('A-gradient-lm','B-joint-lm','C-gradient-memory','D-joint-memory','full-lm','full-memory')]
 for n in runs:extra += ['results/phase3e/'+n+'/'+f for f in ('best.pt','seal.json')]
 extra += ['results/phase3d/w83-kd/'+f for f in ('best.pt','seal.json')];cfg,out=init(a.output,extra)
 assert json.loads((ROOT/'results/phase3e/null-probe-v1/summary.json').read_text())['status']=='PASS','Full/new delayed recall competence negative failed; do not tune confirmation'
 master=load_model(cfg['model']).requires_grad_(False);mappings=json.loads((ROOT/mp).read_text());ghost=json.loads((ROOT/gp).read_text());rejected={r['strategy'] for r in json.loads((ROOT/'results/phase3e/discovery-v2/gates.json').read_text()) if r.get('pass') is False};guard=Guard();records=[];checks=[];started=time.monotonic();docs=rows(data+'/wiki-confirmation.jsonl');recall=rows(data+'/recall-confirmation.jsonl');lambada=rows('results/phase3e/lambada-v1/test.jsonl')
 candidates=['full',*[n for n in mappings if n not in rejected],*ghost,*runs,'historical83kd']
 for name in candidates:
  guard.check()
  if name=='full':candidate=master
  elif name in mappings:candidate=physical_selection(master,{int(k):v for k,v in mappings[name]['selection'].items()})
  elif name=='ghost_head':candidate=physical_selection(master,{int(k):v for k,v in ghost[name]['selection'].items()})
  elif name=='ghost_state106':candidate=state_prune(master,{int(k):v for k,v in ghost[name]['state_coordinates'].items()})
  elif name=='historical83kd':
   old=json.loads((ROOT/'research/phase3d/config.json').read_text());candidate,_=load_candidate(master,orders(cfg['model']),'results/phase3d/w83-kd',old);merge(candidate);candidate.requires_grad_(False)
  else:
   root=ROOT/'results/phase3e'/name;assert json.loads((root/'summary.json').read_text())['status']=='PASS';ck=torch.load(root/'best.pt',map_location='cpu',weights_only=False);assert ck['model']==cfg['model'] and ck['rank']==8 and ck['alpha']==16
   expected={i:list(range(24)) for i in range(24)} if ck['structure']=='full' else {int(k):v for k,v in mappings[ck['structure']]['selection'].items()};assert expected==ck['selection']
   candidate=copy.deepcopy(master) if ck['structure']=='full' else physical_selection(master,expected);add_adapters(candidate,8,16);restore_trainable(candidate,ck['trainable']);merge(candidate);candidate.requires_grad_(False)
  # Use calibration ONLY for numerical gating, not a confirmation-selected input.
  ids=torch.tensor(rows(data+'/wiki-calibration.jsonl')[0]['tokens'][:129],device='cuda')[None];cache=InferenceParams(2048,1);candidate(ids[:,:128],inference_params=cache);cache.seqlen_offset=128;actual=candidate(ids[:,128:],inference_params=cache).logits;ref=candidate(ids).logits[:,-1:];err=errors(actual,ref);accepted=bool(torch.allclose(actual,ref,atol=TOL['atol'],rtol=TOL['rtol'])) and err['relative_l2']<=TOL['relative_l2'];checks.append({'strategy':name,'pass':accepted,'error':err,'parameter_storage_bytes':unique_bytes(list(candidate.parameters())),'state_cache_bytes':sum(t.numel()*t.element_size() for pair in cache.key_value_memory_dict.values() for t in pair)});write(out/'gates.json',checks)
  if not accepted:
   if candidate is not master:del candidate
   continue
  for r in docs+recall:
   guard.check();y=candidate(torch.tensor(r['tokens'],device='cuda')[None]).logits
   records.append({'strategy':name,'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'delay':r.get('delay_inserted_tokens'),'input_sha256':r['input_sha256'],**stats(y,r)})
  for r in lambada:
   guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];cache=InferenceParams(2048,1);y=candidate(ids,inference_params=cache,num_last_tokens=1).logits;cache.seqlen_offset=ids.shape[1];generated=[]
   for _ in r['target']:
    token=y[:,-1].argmax(-1)[:,None];generated.append(int(token));y=candidate(token,inference_params=cache,num_last_tokens=1).logits;cache.seqlen_offset+=1
   records.append({'strategy':name,'id':r['id'],'family_id':r['id'],'task':'lambada','correct':int(generated==r['target']),'target':r['target'],'generated':generated,'input_sha256':r['input_sha256']})
  write(out/'rows.json',records);print(name,len(records),flush=True)
  if candidate is not master:del candidate
  del y,cache;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTED_CONFIGS' if any(not r['pass'] for r in checks) else 'PASS','rows':len(records),'candidates':len(candidates),'seconds':time.monotonic()-started,'excluded_prior_numerical_failure':sorted(rejected),'scope':'One frozen independent confirmation, 28 docs,128 families three delays,64 LAMBADA. GHOST-state106 distinct axis; historical training distinct corpus; no system speed claim.'});seal(out)
if __name__=='__main__':main()
