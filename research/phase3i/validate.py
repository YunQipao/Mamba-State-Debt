"""New dose/readout interface gates, using accepted CUDA and independent Torch math."""
from icommon import *
from iruntime import *
from mamba_ssm.utils.generation import InferenceParams

def main():
 data=CFG['data']+'/language-calibration.jsonl';cfg,out=init('results/phase3i/validation-v1',[data,'results/phase3i/data-audit-v1/seal.json']);master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);checks=[];source=rows(data);positive=[]
 for r in source:
  ids=torch.tensor(r['tokens'][:160],device='cuda')[None];native=InferenceParams(4096,1);truth=master(ids,inference_params=native).logits;session=StateSession(full);y=session.feed(model,ids[:,:128]);parts=[y]
  for token in ids[:,128:].split(1,1):parts.append(session.feed(model,token))
  cc=[compare(torch.cat(parts,1),truth,TOL)]+[compare(t,native.key_value_memory_dict[i][j],TOL) for i,pair in session.cache.items() for j,t in enumerate(pair)];ok=all(x['pass'] for x in cc);positive.append(ok);checks.append({'kind':'native_scan_step_noop','id':r['id'],'pass':ok,'checks':cc})
 assert sum(positive)>=3,'Too few calibration Native gates; no substitute or relaxed tolerance'
 ids=torch.tensor(source[positive.index(True)]['tokens'][:160],device='cuda')[None]
 for c in ({'kind':'D','id':'D-identity','fraction':.75,'region':'all','d_keep':1},{'kind':'gain','id':'gain-identity','region':'all','gain':1}):
  s=StateSession(make_case(model,c));got=s.feed(model,ids);ref=StateSession(full);target=ref.feed(model,ids);cc=[compare(got,target,TOL),*check_pairs(s,ref)];checks.append({'kind':c['id'],'pass':all(x['pass'] for x in cc),'checks':cc})
 torch.manual_seed(cfg['seed']);m=model.backbone.layers[0].mixer;heads=sorted(orders(cfg['model'])[0][:18]);tier=StateOnlyDose(m,heads,.5);x=torch.randn(1,3,24,64,device='cuda');z=torch.randn(1,3,1536,device='cuda');term=torch.randn(1,3,18,64,device='cuda');tier.full_x=x.clone();got=tier._readout(term.flatten(-2),z);expanded=torch.zeros_like(x);expanded[:,:,heads]=term;value=(x*tier.full_D[:,None]+expanded).flatten(-2).double()
 if not tier.norm_before_gate:value=value*F.silu(z.double())
 value=value*torch.rsqrt(value.square().mean(-1,keepdim=True)+tier.eps)*tier.norm_weight.double()
 if tier.norm_before_gate:value=value*F.silu(z.double())
 target=F.linear(value.float(),tier.out_weight,tier.out_bias);cc=[compare(got,target,TOL)];checks.append({'kind':'fractional_D_stateonly_independent_fp64_readout','pass':all(x['pass'] for x in cc),'checks':cc})
 ref=StateSession(full);ref.feed(model,ids[:,:128]);a=ref.branch();before=ref.cache[0][1].clone();a.cache[0][1].zero_();checks.append({'kind':'branch_isolation','pass':torch.equal(before,ref.cache[0][1])});bad=ref.branch();bad.cache[0][0].zero_();by=bad.feed(model,ids[:,128:]);good=ref.branch();gy=good.feed(model,ids[:,128:]);checks.append({'kind':'missing_Conv_negative_detected','pass':not compare(by,gy,TOL)['pass']});bad=ref.branch();bad.cache[0][1].copy_(bad.cache[0][1].roll(1,1));by=bad.feed(model,ids[:,128:]);checks.append({'kind':'wrong_head_index_negative_detected','pass':not compare(by,gy,TOL)['pass']});write(out/'checks.json',checks)
 required=[x for x in checks if x['kind']!='native_scan_step_noop'];assert all(x['pass'] for x in required),'New interface or negative control failed';finish(out,{'status':'PASS_WITH_NATIVE_CALIBRATION_REJECTIONS' if not all(positive) else 'PASS','native_accepted':sum(positive),'native_requested':len(positive),'new_interface_checks':len(required),'scope':'Original tolerances, no new numerical patch. Any rejected calibration record stays rejected; independent confirmation input gates remain mandatory.'})
if __name__=='__main__':main()
