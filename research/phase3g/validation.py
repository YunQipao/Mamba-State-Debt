"""New paths need Native forward, cache and independent fixed-input projection checks."""
import argparse,gc
from common import *
from state_runtime import *
from selection import calibration
from ghost_control import state_prune
from calibrate import coefficients
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/language-calibration.jsonl';cfg,out=init(a.output,[data,'results/phase3g/calibration-v1/bases.pt','results/phase3g/calibration-v1/ghost-mappings.json','results/phase3g/calibration-v1/seal.json']);master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);base=calibration();ids=torch.tensor(rows(data)[0]['tokens'][:257],device='cuda')[None];native=InferenceParams(4096,1);truth=master(ids,inference_params=native).logits;full=make_tiers(model);records=[]
 def check(name,checks):
  r={'test':name,'pass':all(v['pass'] for v in checks),'checks':checks};records.append(r);write(out/'rows.json',records)
 s=StateSession(full);y=s.feed(model,ids);check('identity_scan_native',[compare(y,truth,TOL)]+[compare(t,native.key_value_memory_dict[i][j],TOL) for i,pair in s.cache.items() for j,t in enumerate(pair)])
 st=StateSession(full);st.feed(model,ids[:,:128]);parts=[st.feed(model,t) for t in ids[:,128:].split(1,1)];check('identity_step_native',[compare(torch.cat(parts,1),truth[:,128:],TOL)]+[compare(t,native.key_value_memory_dict[i][j],TOL) for i,pair in st.cache.items() for j,t in enumerate(pair)])
 q=[x.to('cuda') for x in base['q']];rot=[t.share_q(v) for t,v in zip(full,q)];rs=StateSession(rot);yr=rs.feed(model,ids);check('full_rank_rotation_native',[compare(yr,truth,TOL)]+[compare(rs.cache[i][1],native.key_value_memory_dict[i][1]@q[i],TOL) for i in range(24)])
 coords=json.loads((ROOT/'results/phase3g/calibration-v1/ghost-mappings.json').read_text())['96']['coordinates'];eye=torch.eye(128,device='cuda');cq=[eye[:,v] for v in coords];ct=[t.share_q(v) for t,v in zip(full,cq)];cs=StateSession(ct);cy=cs.feed(model,ids);narrow=state_prune(master,{i:v for i,v in enumerate(coords)});nc=InferenceParams(4096,1);ny=narrow(ids,inference_params=nc).logits;checks=[compare(cy,ny,TOL)]
 for i in range(24):
  width=master.backbone.layers[i].mixer.d_ssm;index=torch.tensor(list(range(width))+[width+j for j in coords[i]]+[width+128+j for j in coords[i]],device='cuda');checks+=[compare(cs.cache[i][1],nc.key_value_memory_dict[i][1],TOL),compare(cs.cache[i][0].index_select(1,index),nc.key_value_memory_dict[i][0],TOL)]
 check('coordinate_native_physical',checks);del narrow;gc.collect();torch.cuda.empty_cache()
 capture={};handles=[master.backbone.layers[i].mixer.register_forward_pre_hook(lambda m,a,i=i:capture.update({i:a[0].detach().clone()})) for i in (0,12,23)];master(ids)
 for h in handles:h.remove()
 for i in (0,12,23):
  h=capture[i];m=master.backbone.layers[i].mixer;x,b,c,dt=coefficients(m,h);state=torch.zeros(1,m.nheads,m.headdim,128,device='cuda',dtype=torch.float64)
  for t in range(h.shape[1]):state=state*torch.exp(dt[:,t].double()*(-m.A_log.double().exp()))[:,:,None,None]+(dt[:,t,:,None,None].double()*x[:,t].double().unsqueeze(-1))*b[:,t,None,None,:].double()
  tier=full[i].share_q(q[i][:,:96]);cv,ss=tier.allocate(h);tier.scan(h,cv,ss);check('fixed_local_fp64_projection_layer'+str(i),[compare(ss,state@q[i][:,:96].double(),TOL)])
 branch=st.branch();assert all(t.data_ptr()!=st.cache[i][j].data_ptr() for i,p in branch.cache.items() for j,t in enumerate(p));saved=st.cache[0][1].clone();branch.cache[0][1].add_(1);check('branch_isolation',[compare(st.cache[0][1],saved,TOL)])
 bad=s.branch();bad.cache[0][1]=bad.cache[0][1].roll(1,-1);wrong=compare(bad.cache[0][1],s.cache[0][1],TOL);assert not wrong['pass'],'Wrong state coordinates not detected'
 prefix=StateSession(full);prefix.feed(model,ids[:,:128]);good=prefix.branch();gy=good.feed(model,ids[:,128:129]);missing=prefix.branch()
 for pair in missing.cache.values():pair[0].zero_()
 negative=compare(missing.feed(model,ids[:,128:129]),gy,TOL);assert not negative['pass'],'Missing Conv history not detected'
 reduced=transform(prefix,ct);restored=transform(reduced,full);positive=prefix.branch();positive.params.seqlen_offset=prefix.offset;check('zero_interval_no_switch',[compare(positive.feed(model,ids[:,128:129]),gy,TOL)])
 # Compression/drop-expand even at zero tokens is NOT a no-op: separately record loss.
 write(out/'negative.json',{'wrong_coordinate_detected':not wrong['pass'],'missing_conv_detected':not negative['pass'],'drop_expand_gap0_error':errors(restored.cache[0][1],prefix.cache[0][1]),'scope':'Explicit project/drop/expand loses prefix complement even with zero skipped updates; do not call that gap debt.'})
 write(out/'summary.json',{'status':'PASS' if all(r['pass'] for r in records) else 'BLOCKED','thresholds_unchanged':True,'tests':len(records),'passed':sum(r['pass'] for r in records),'scope':'Native full, true coordinate-pruned Native, full-rank rotation, independent actual-local FP64 recurrence, cache isolation and negatives. Does not relax input-specific dynamic no-op requirements.'});seal(out)
if __name__=='__main__':main()
