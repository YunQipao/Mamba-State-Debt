"""Bounded discovery-only cache Oracles for the already-confirmed path mechanism."""
from hcommon import *
from h_runtime import *
from dynamic import losses
from mamba_ssm.utils.generation import InferenceParams

def main():
 data=CFG['data']+'/language-discovery.jsonl';cfg,out=init('results/phase3h/conv-ssm-diagnostic-v1',[data,'research/phase3h/ORACLE_DIAGNOSTIC_PROTOCOL.md','results/phase3g/calibration-v1/bases.pt','results/phase3e/mappings-v2/mappings.json'],spec={'scope':'Post-primary bounded8-discovery-doc Oracle, not independent confirmation.'});master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);rr=rows(data);records=[];gates=[];guard=Guard()
 for r in rr:
  guard.check();ids=torch.tensor(r['tokens'][:385],device='cuda')[None];prefix=StateSession(full);prefix.feed(model,ids[:,:128]);fend=prefix.branch();fend.feed(model,ids[:,128:256]);fp=fend.branch();fy=fp.feed(model,ids[:,256:384]);npref=InferenceParams(4096,1);ny=master(ids[:,:384],inference_params=npref).logits;nf=StateSession(full);nf.params.key_value_memory_dict=npref.key_value_memory_dict;checks=[compare(fy,ny[:,256:],TOL),*check_pairs(fp,nf)];gates.append({'id':r['id'],'kind':'native_full_noop','pass':all(x['pass'] for x in checks),'checks':checks});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  for name in ('full-noD','stateonly-joint'):
   ac=transform(prefix,plans(model,name));ac.trace={};ac.feed(model,ids[:,128:256]);trace=ac.trace;ac.trace=None;local=local_replay(model,prefix,trace,full);lift=transform(ac,full);checks=check_pairs(ac,local,ac.tiers);gates.append({'id':r['id'],'case':name,'kind':'same_local_input','pass':all(x['pass'] for x in checks),'checks':checks});write(out/'gates.json',gates)
   if not gates[-1]['pass']:continue
   cv=local.branch();ss=local.branch();both=local.branch()
   for i in local.cache:
    cv.cache[i][0].copy_(fend.cache[i][0]);ss.cache[i][1].copy_(fend.cache[i][1])
    for j in (0,1):both.cache[i][j].copy_(fend.cache[i][j])
   branches={'zero_natural':lift,'local_exact':local,'Full_Conv_Oracle':cv,'Full_SSM_Oracle':ss,'Full_both_Oracle':both}
   for strategy,state in branches.items():
    y=state.feed(model,ids[:,256:384]);records.append({'id':r['id'],'case':name,'strategy':strategy,'windows':losses(y,ids[0,257:385],fy),'oracle':strategy.startswith('Full_')})
    if strategy=='Full_both_Oracle':
     cc=[compare(y,fy,TOL),*check_pairs(state,fp)];gates.append({'id':r['id'],'case':name,'kind':'both_replacement_matches_F','pass':all(x['pass'] for x in cc),'checks':cc})
   write(out/'rows.json',records);write(out/'gates.json',gates);print(r['id'],name,flush=True)
 finish(out,{'status':'PASS' if all(g['pass'] for g in gates) else 'COMPLETE_WITH_REJECTIONS','documents':8,'rows':len(records),'scope':'Exploratory source diagnosis only; Full cache Oracles not low-cost deployable recovery. No main-criterion or threshold change.'})
if __name__=='__main__':main()
