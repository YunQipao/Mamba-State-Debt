"""Frozen role evaluation; failed numerical gates retained, never replaced."""
import argparse,gc
from common import *
from selection import build,predict,resident
from quality import gate_native
from state_runtime import StateSession,cache_bytes
from gate import compare

def state_gate(model,tiers,row):
 ids=torch.tensor(row['tokens'][:160],device='cuda')[None]
 if tiers is None:return gate_native(model,row)
 s=StateSession(tiers);s.feed(model,ids[:,:128]);ys=[s.feed(model,t) for t in ids[:,128:].split(1,1)];whole=StateSession(tiers);y=whole.feed(model,ids);checks=[compare(torch.cat(ys,1),y[:,128:],TOL)]+[compare(t,whole.cache[i][j],TOL) for i,pair in s.cache.items() for j,t in enumerate(pair)];return {'pass':all(c['pass'] for c in checks),'checks':checks,'cache_bytes':cache_bytes(s)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],default='discovery');p.add_argument('--models',nargs='+');p.add_argument('--inherit-full');a=p.parse_args();assert json.loads((ROOT/'results/phase3g/validation-v2/summary.json').read_text())['status']=='PASS','New runtime gate required';data='results/phase3g/data-v2';extra=[data+'/language-calibration.jsonl',data+f'/language-{a.role}.jsonl',data+f'/memory-{a.role}.jsonl','results/phase3g/calibration-v1/seal.json','results/phase3g/calibration-v1/bases.pt','results/phase3g/calibration-v1/ghost-mappings.json','results/phase3e/mappings-v2/mappings.json'];names=['full','ghost-112','ghost-96','ghost-64','ghost-32','energy-96','random-96-1207093','random-96-1207094','random-96-1207095','bass-128','bass-112','bass-96','bassdt-96','bass-64','bass-32','gradient-18','joint-18','anchor-18','gradient-21']
 if a.role=='confirmation':
  lock=json.loads((ROOT/'research/phase3g/CONFIRMATION_LOCK.json').read_text());names=lock['static_models'];extra+=['research/phase3g/CONFIRMATION_LOCK.json',data+'/lambada-confirmation.jsonl']
 if (ROOT/'results/phase3g/spar-weighted64-v1/seal.json').exists():
  extra+=['results/phase3g/spar-weighted64-v1/seal.json']
  if a.role=='discovery':names+=['spar-64','sparr-64']
 if (ROOT/'results/phase3g/ghost2-calibration-v1/seal.json').exists():
  extra+=['results/phase3g/ghost2-calibration-v1/seal.json','results/phase3g/ghost2-calibration-v1/mappings.json']
  if a.role=='discovery':names+=['ghost2-112','ghost2-96','ghost2-64','ghost2-32']
 if (ROOT/'results/phase3g/spar-weighted112-v1/seal.json').exists():
  extra+=['results/phase3g/spar-weighted112-v1/seal.json']
  if a.role=='discovery':names+=['sparr-112','sparfull-112']
 if a.models:
  assert a.role=='discovery' and set(a.models)<=set(names);names=a.models
 if a.inherit_full:extra+=[a.inherit_full+'/seal.json',a.inherit_full+'/rows.json']
 if any(n.startswith(('bass-','spar-','sparr-','sparfull-')) for n in names):
  assert json.loads((ROOT/'results/phase3g/validation-weighted-v1/summary.json').read_text())['status']=='PASS';extra+=['results/phase3g/validation-weighted-v1/seal.json']
 cfg,out=init(a.output,extra,spec={'role':a.role,'models':names});master=load_model(cfg['model']).requires_grad_(False);docs=rows(data+f'/language-{a.role}.jsonl');mem=rows(data+f'/memory-{a.role}.jsonl');cal=rows(data+'/language-calibration.jsonl')[0];guard=Guard();records=[];gates=[]
 for name in names:
  guard.check();m,tiers,description=build(master,name);g=state_gate(m,tiers,cal);g.update({'model':name,'description':description,'all_model_and_tier_storage_bytes':resident(m,tiers)});gates.append(g);write(out/'gates.json',gates)
  if g['pass']:
   for r in docs+mem:
    guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];y=predict(m,tiers,ids);record={'model':name,**{k:r[k] for k in ('id','family_id','task','facts','delay','input_sha256') if k in r},**stats(y,r)};records.append(record)
    if name=='full' and a.role=='discovery' and r['task']!='wiki':records.append({**record,'id':r['id']+'/null','task':'null-'+r['task'],**stats(predict(m,tiers,torch.tensor(r['null_tokens'],device='cuda')[None]),r)})
   if a.role=='confirmation':
    from mamba_ssm.utils.generation import InferenceParams
    for r in rows(data+'/lambada-confirmation.jsonl'):
     ids=torch.tensor(r['tokens'],device='cuda')[None];generated=[];s=StateSession(tiers) if tiers else None;c=InferenceParams(4096,1) if tiers is None else None;y=s.feed(m,ids) if s else m(ids,inference_params=c).logits
     if c:c.seqlen_offset=ids.shape[1]
     for _ in r['target']:
      token=y[:,-1].argmax(-1)[:,None];generated.append(token.item());y=s.feed(m,token) if s else m(token,inference_params=c).logits
      if c:c.seqlen_offset+=1
     records.append({'model':name,'id':r['id'],'family_id':r['family_id'],'task':'lambada','correct':int(generated==r['target']),'generated':generated,'target':r['target']})
  write(out/'rows.json',records);print(name,g['pass'],len(records),flush=True);del m,tiers;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTIONS' if any(not g['pass'] for g in gates) else 'PASS','models':names,'role':a.role,'inherited_full_run':a.inherit_full,'rows':len(records),'scope':'Untrained paired evaluation. Nonuniform padded SPAR quality cannot imply compact memory or speed.'});seal(out)
if __name__=='__main__':main()
