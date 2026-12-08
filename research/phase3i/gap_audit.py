"""Companion internal-gap CE, without repeating completed post-gap predictions."""
from icommon import *
from iruntime import *
from mamba_ssm.utils.generation import InferenceParams

def main():
 data=CFG['data']+'/language-discovery.jsonl';extra=[data,'results/phase3i/discovery-v1/seal.json','research/phase3i/GAP_WINDOW_AUDIT.md','results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json'];cfg,out=init('results/phase3i/gap-audit-v1',extra);old=json.loads((ROOT/'results/phase3i/discovery-v1/rows.json').read_text());idx={(r['id'],r['case']):r for r in old if r['strategy']=='local_exact'};cases=json.loads((ROOT/'research/phase3i/candidates.json').read_text());master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);rr=[];gates=[];guard=Guard()
 for r in rows(data):
  if not any((r['id'],c['id']) in idx for c in cases):continue
  guard.check();ids=torch.tensor(r['tokens'][:257],device='cuda')[None];prefix=StateSession(full);prefix.feed(model,ids[:,:128]);fend=prefix.branch();fgy=fend.feed(model,ids[:,128:256]);native=InferenceParams(4096,1);ny=master(ids[:,:256],inference_params=native).logits[:,128:];cc=[compare(fgy,ny,TOL)]+[compare(t,native.key_value_memory_dict[i][j],TOL) for i,pair in fend.cache.items() for j,t in enumerate(pair)];gates.append({'id':r['id'],'kind':'native_prefix_gap','pass':all(c['pass'] for c in cc),'checks':cc});write(out/'gates.json',gates)
  if not gates[-1]['pass']:continue
  for c in cases:
   if (r['id'],c['id']) not in idx:continue
   s=transform(prefix,make_case(model,c));y=s.feed(model,ids[:,128:256]);legacy=losses(y,ids[0,129:257],fgy)['128'];oldn=idx[r['id'],c['id']]['gap_quality']['nll'];check=compare(torch.tensor(legacy['nll']),torch.tensor(oldn),TOL);gates.append({'id':r['id'],'case':c['id'],'kind':'legacy_gap_nll_identity','pass':check['pass'],'check':check})
   if not check['pass']:continue
   gap=losses(y[:,:127],ids[0,129:256],fgy[:,:127])['128'];gap['kl_full_candidate']=legacy['kl_full_candidate'];gap['top1_agreement']=legacy['top1_agreement'];rr.append({'id':r['id'],'case':c['id'],'internal_gap_predictions':127,'gap_quality':gap,'legacy_gap_quality128':legacy,'active_cache_bytes':cache_bytes(s)});write(out/'rows.json',rr)
  write(out/'gates.json',gates);print(r['id'],len(rr),flush=True);gc.collect()
 finish(out,{'status':'PASS' if all(x['pass'] for x in gates) else 'COMPLETE_WITH_REJECTIONS','rows':len(rr),'scope':'Internal127 CE only,128 label-free KL; no original future prediction/state rerun, no original rewrite.'})
if __name__=='__main__':main()
