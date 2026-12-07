"""Frozen quality input evaluation; no new ranking or threshold selection."""
import argparse,gc
from common import *
from training import add_adapters,restore_trainable,merge
from mamba_ssm.utils.generation import InferenceParams
from gate import compare

def load_trained(master,name):
 root=ROOT/'results/phase3f'/name;assert json.loads((root/'summary.json').read_text())['status']=='PASS';ck=torch.load(root/'best.pt',map_location='cpu',weights_only=False);assert ck['model']=='mamba2-130m' and ck['rank']==8 and ck['alpha']==16;assert ck['selection']==selection(ck['structure']);m=candidate(master,ck['structure']);add_adapters(m,8,16);restore_trainable(m,ck['trainable']);merge(m);return m.eval().requires_grad_(False)
def gate_native(m,row):
 ids=torch.tensor(row['tokens'][:160],device='cuda')[None];cache=InferenceParams(4096,1);m(ids[:,:128],inference_params=cache);cache.seqlen_offset=128;ys=[]
 for token in ids[:,128:].split(1,1):ys.append(m(token,inference_params=cache).logits);cache.seqlen_offset+=1
 actual=torch.cat(ys,1);ref=m(ids).logits[:,128:];checks=[compare(actual,ref,TOL)];whole=InferenceParams(4096,1);m(ids,inference_params=whole)
 checks += [compare(t,whole.key_value_memory_dict[i][j],TOL) for i,pair in cache.key_value_memory_dict.items() for j,t in enumerate(pair)];return {'pass':all(x['pass'] for x in checks),'checks':checks,'cache_bytes':sum(t.numel()*t.element_size() for pair in cache.key_value_memory_dict.values() for t in pair),'parameter_bytes':unique_bytes(list(m.parameters()))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],default='discovery');a=p.parse_args();data='results/phase3f/data-v1';extra=[data+f'/{n}-{a.role}.jsonl' for n in ('language','memory')]+[data+'/language-calibration.jsonl','results/phase3e/mappings-v2/mappings.json'];names=['full','gradient','joint','anchor']
 if a.role=='confirmation':
  lock=json.loads((ROOT/'research/phase3f/CONFIRMATION_LOCK.json').read_text());names=[n for n in lock['models'] if not n.startswith('train-') or (ROOT/'results/phase3f'/n/'seal.json').exists()];extra+=['research/phase3f/CONFIRMATION_LOCK.json',data+'/lambada-confirmation.jsonl']+[f'results/phase3f/{n}/best.pt' for n in names if n.startswith('train-')]
 
 if a.role=='confirmation':
  for required in lock['required_input_gates']:assert (ROOT/required).exists()
  extra += lock['required_input_gates']
 cfg,out=init(a.output,extra,spec={'role':a.role,'models':names});master=load_model().requires_grad_(False);guard=Guard();records=[];gates=[];docs=rows(data+f'/language-{a.role}.jsonl');memory=rows(data+f'/memory-{a.role}.jsonl');cal=rows(data+'/language-calibration.jsonl')[0]
 for name in names:
  m=master if name=='full' else load_trained(master,name) if name.startswith('train-') else candidate(master,name)
  g=gate_native(m,cal);gates.append({'model':name,**g});write(out/'gates.json',gates)
  if not g['pass']:
   print('REJECT',name,flush=True)
   if m is not master:del m
   continue
  for r in docs+memory:
   guard.check();y=m(torch.tensor(r['tokens'],device='cuda')[None]).logits;rec={'model':name,'id':r['id'],'family_id':r.get('family_id',r['id']),'task':r['task'],'delay':r.get('delay_inserted_tokens'),'query_number':r.get('query_number',1),'input_sha256':r['input_sha256'],**stats(y,r)};records.append(rec)
   if a.role=='discovery' and name=='full':
    y=m(torch.tensor(r['null_tokens'],device='cuda')[None]).logits if r['task']!='wiki' else None
    if y is not None:records.append({**rec,'id':r['id']+'/null','task':'null-'+r['task'],**stats(y,r)})
  if a.role=='confirmation':
   for r in rows(data+'/lambada-confirmation.jsonl'):
    guard.check();ids=torch.tensor(r['tokens'],device='cuda')[None];c=InferenceParams(4096,1);y=m(ids,inference_params=c).logits;c.seqlen_offset=ids.shape[1];gen=[]
    for _ in r['target']:
     token=y[:,-1].argmax(-1)[:,None];gen.append(token.item());y=m(token,inference_params=c).logits;c.seqlen_offset+=1
    records.append({'model':name,'id':r['id'],'family_id':r['id'],'task':'lambada','correct':int(gen==r['target']),'generated':gen,'target':r['target']})
  write(out/'rows.json',records);print(name,len(records),flush=True)
  if m is not master:del m
  gc.collect();torch.cuda.empty_cache()
 validation=[]
 if a.role=='discovery':
  for r in rows(data+'/language-validation.jsonl'):
   y=master(torch.tensor(r['tokens'],device='cuda')[None]).logits;validation.append({'id':r['id'],**stats(y,r)})
 write(out/'full-validation.json',validation);write(out/'summary.json',{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(records),'models':names,'role':a.role,'scope':'No tuning on confirmation; all rejected configurations retained, no substitute seeds.'});seal(out)
if __name__=='__main__':main()
