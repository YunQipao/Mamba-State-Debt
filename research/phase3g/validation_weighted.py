"""Only additional Delta-weighted basis checks; original runtime controls remain inherited."""
import argparse,json
from common import *
from state_runtime import *
from selection import calibration
from calibrate import coefficients
from gate import compare

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3g/data-v2/language-calibration.jsonl';old='results/phase3g/validation-v2';cfg,out=init(a.output,[data,old+'/seal.json',old+'/rows.json','results/phase3g/calibration-v1/bases.pt'],spec={'basis_key':'q_dt','scope':'Only new weighted-basis Native/full-local reference checks; original nine runtime controls inherited'});assert json.loads((ROOT/old/'summary.json').read_text())['status']=='PASS';records=json.loads((ROOT/old/'rows.json').read_text());master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);base=calibration();q=[v.to('cuda') for v in base['q_dt']];ids=torch.tensor(rows(data)[0]['tokens'][:257],device='cuda')[None];nc=InferenceParams(4096,1);truth=master(ids,inference_params=nc).logits;rt=[t.share_q(v) for t,v in zip(full,q)];s=StateSession(rt);y=s.feed(model,ids);checks=[compare(y,truth,TOL)]+[compare(s.cache[i][1],nc.key_value_memory_dict[i][1]@q[i],TOL) for i in range(24)];records.append({'test':'weighted_full_rank_native','pass':all(c['pass'] for c in checks),'checks':checks})
 capture={};handles=[master.backbone.layers[i].mixer.register_forward_pre_hook(lambda m,a,i=i:capture.update({i:a[0].detach().clone()})) for i in (0,12,23)];master(ids)
 for h in handles:h.remove()
 for i in (0,12,23):
  h=capture[i];m=master.backbone.layers[i].mixer;x,b,c,dt=coefficients(m,h);state=torch.zeros(1,m.nheads,m.headdim,128,device='cuda',dtype=torch.float64)
  for t in range(h.shape[1]):state=state*torch.exp(dt[:,t].double()*(-m.A_log.double().exp()))[:,:,None,None]+(dt[:,t,:,None,None].double()*x[:,t].double().unsqueeze(-1))*b[:,t,None,None,:].double()
  tier=full[i].share_q(q[i][:,:96]);cv,ss=tier.allocate(h);tier.scan(h,cv,ss);g=compare(ss,state@q[i][:,:96].double(),TOL);records.append({'test':'weighted_local_fp64_layer'+str(i),'pass':g['pass'],'checks':[g]})
 write(out/'rows.json',records);write(out/'summary.json',{'status':'PASS' if all(r['pass'] for r in records) else 'BLOCKED','tests':len(records),'passed':sum(r['pass'] for r in records),'basis_key':'q_dt','original_runtime_controls':old,'scope':'Original FP32 tolerances, additional basis values only, no new kernel/numeric patch.'});seal(out)
if __name__=='__main__':main()
