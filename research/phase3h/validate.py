"""New control/cross-layout gates before any H inference conclusions."""
import argparse
from hcommon import *
from h_runtime import *
from mamba_ssm.utils.generation import InferenceParams

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--model',default='mamba2-130m');a=p.parse_args();cfg,out=init(a.output,[CFG['data']+'/language-calibration.jsonl','results/phase3g/calibration-v1/bases.pt','results/phase3g/spar-weighted112-v1/summary.json','results/phase3g/ghost2-calibration-v1/mappings.json','results/phase3e/mappings-v2/mappings.json']+(['results/phase3h/basis-370-v1/bases.pt'] if a.model=='mamba2-370m' else []),model=a.model);master=load_model(a.model).requires_grad_(False);model=attach_state(master);full=make_tiers(model);ids=torch.tensor(rows(CFG['data']+'/language-calibration.jsonl')[0]['tokens'][:385],device='cuda')[None];records=[]
 def save(name,checks,negative=False):
  ok=all(c['pass'] for c in checks);records.append({'test':name,'pass':not ok if negative else ok,'negative':negative,'checks':checks});write(out/'gates.json',records);print(name,records[-1]['pass'],flush=True)
 nc=InferenceParams(4096,1);truth=master(ids[:,:384],inference_params=nc).logits;s=StateSession(full);got=s.feed(model,ids[:,:384]);nref=StateSession(full);nref.params.key_value_memory_dict=nc.key_value_memory_dict;save('identity_native_full',[compare(got,truth,TOL),*check_pairs(s,nref)])
 pre=StateSession(full);pre.feed(model,ids[:,:128]);checkpoint=pre.branch();seg=pre.branch();gy=seg.feed(model,ids[:,128:256]);py=seg.feed(model,ids[:,256:384]);save('full_segmented_noop',[compare(py,truth[:,256:384],TOL),*check_pairs(seg,s)])
 fork=pre.branch();original=pre.cache[0][1].clone();fork.cache[0][1].zero_();save('branch_isolation',[{'pass':torch.equal(original,pre.cache[0][1]) and fork.cache[0][1].data_ptr()!=pre.cache[0][1].data_ptr()}]);fresh=StateSession(full);save('reset_empty',[{'pass':not fresh.cache and fresh.offset==0}])
 # Active-state path vs full-state independently masked recurrent readout; both retain Full instantaneous path.
 count=round(master.backbone.layers[0].mixer.nheads*.75);kinds=['gradient','joint'] if a.model=='mamba2-130m' else ['gradient']
 for kind in kinds:
  selection=selectors(model,kind,count);compact=[HeadStateOnly(l.mixer,selection[i],True) for i,l in enumerate(model.backbone.layers)];masked=[HeadStateOnly(l.mixer,selection[i],False) for i,l in enumerate(model.backbone.layers)];ac=transform(pre,compact);ar=transform(pre,masked);ac.trace={};yc=ac.feed(model,ids[:,128:256]);trace=ac.trace;ac.trace=None;yr=ar.feed(model,ids[:,128:256]);save(kind+'_compact_vs_masked',[compare(yc,yr,TOL),*check_pairs(ac,ar,compact)]);local=local_replay(model,checkpoint,trace,full);save(kind+'_same_local_input',check_pairs(ac,local,compact))
 if a.model=='mamba2-130m':
  # Gradual removal of D and normalization features must reach ordinary logical Head semantics.
  aa=transform(pre,plans(model,'joint-selectednorm'));bb=transform(pre,plans(model,'head-joint'));ya=aa.feed(model,ids[:,128:256]);yb=bb.feed(model,ids[:,128:256]);checks=[compare(ya,yb,TOL)]
  for i,t in enumerate(bb.tiers):checks.extend([compare(aa.cache[i][0][:,t.conv_ids],bb.cache[i][0],TOL),compare(aa.cache[i][1],bb.cache[i][1],TOL)])
  save('selectednorm_vs_ordinary_head',checks)
  for name in ('bass-112','sparr-112','sparfull-112'):
   m,compact,padded,desc=compact_build(master,name);cs=StateSession(compact);ps=StateSession(padded);cy=cs.feed(m,ids[:,:128]);ry=ps.feed(m,ids[:,:128]);checks=[compare(cy,ry,TOL)]
   for i,r in enumerate(desc['effective_ranks']):checks.extend([compare(cs.cache[i][0],ps.cache[i][0],TOL),compare(cs.cache[i][1],ps.cache[i][1][...,:r],TOL),{'pass':cs.cache[i][1].shape[-1]==r and cs.cache[i][1].untyped_storage().nbytes()==cs.cache[i][1].numel()*cs.cache[i][1].element_size()}])
   cy=cs.feed(m,ids[:,128:256]);ry=ps.feed(m,ids[:,128:256]);checks.append(compare(cy,ry,TOL))
   for i,r in enumerate(desc['effective_ranks']):checks.extend([compare(cs.cache[i][0],ps.cache[i][0],TOL),compare(cs.cache[i][1],ps.cache[i][1][...,:r],TOL)])
   # Native Triton update supports per-layer non-power-of-two state; check actual token step.
   cy=cs.feed(m,ids[:,256:257]);ry=ps.feed(m,ids[:,256:257]);checks.append(compare(cy,ry,TOL))
   for i,r in enumerate(desc['effective_ranks']):checks.extend([compare(cs.cache[i][0],ps.cache[i][0],TOL),compare(cs.cache[i][1],ps.cache[i][1][...,:r],TOL)])
   longids=torch.tensor(rows(CFG['data']+'/language-calibration.jsonl')[0]['tokens'],device='cuda')[None];lc=StateSession(compact);lp=StateSession(padded);checks.append(compare(lc.feed(m,longids),lp.feed(m,longids),TOL))
   for i,r in enumerate(desc['effective_ranks']):checks.extend([compare(lc.cache[i][0],lp.cache[i][0],TOL),compare(lc.cache[i][1],lp.cache[i][1][...,:r],TOL)])
   save(name+'_compact_padding_scan_step',checks);write(out/(name+'-layout.json'),{'description':desc,'compact_bytes':cache_bytes(cs),'padded_bytes':cache_bytes(ps),'basis_bytes':sum(t.q.numel()*t.q.element_size() for t in compact if t.q is not None),'actual_shapes':[list(ss.shape) for cv,ss in cs.cache.values()]});del m,compact,padded,cs,ps;gc.collect();torch.cuda.empty_cache()
 if a.model=='mamba2-370m':
  from calibrate import coefficients
  base=torch.load(ROOT/'results/phase3h/basis-370-v1/bases.pt',map_location='cpu',weights_only=False);qs=[q.to('cuda') for q in base['q_dt']];rot=make_tiers(model,qs);ss=StateSession(rot);yy=ss.feed(model,ids[:,:256]);nr=InferenceParams(4096,1);nt=master(ids[:,:256],inference_params=nr).logits;cc=[compare(yy,nt,TOL)]+[compare(ss.cache[i][1],nr.key_value_memory_dict[i][1]@qs[i],TOL) for i in ss.cache];save('370_full_rank_balanced_native',cc)
  capture_inputs={};hooks=[master.backbone.layers[i].mixer.register_forward_pre_hook(lambda mod,args,i=i:capture_inputs.update({i:args[0].detach().clone()})) for i in (0,24,47)];master(ids[:,:256])
  for h in hooks:h.remove()
  for i in (0,24,47):
   h=capture_inputs[i];mm=master.backbone.layers[i].mixer;x,b,c,dt=coefficients(mm,h);state=torch.zeros(1,mm.nheads,mm.headdim,128,device='cuda',dtype=torch.float64)
   for tt in range(h.shape[1]):state=state*torch.exp(dt[:,tt].double()*(-mm.A_log.double().exp()))[:,:,None,None]+(dt[:,tt,:,None,None].double()*x[:,tt].double().unsqueeze(-1))*b[:,tt,None,None,:].double()
   tier=full[i].share_q(qs[i][:,:96]);cv,st=tier.allocate(h);tier.scan(h,cv,st);save('370_local_fp64_layer'+str(i),[compare(st,state@qs[i][:,:96].double(),TOL)])
 bad=s.branch();bad.cache[0][1].copy_(s.cache[0][1].roll(1,1));save('wrong_state_index',check_pairs(bad,s),True);bad=s.branch();bad.cache[0][0].zero_();save('omitted_conv_history',check_pairs(bad,s),True)
 finish(out,{'status':'PASS' if all(r['pass'] for r in records) else 'BLOCKED','tests':len(records),'passed':sum(r['pass'] for r in records),'scope':'Original FP32 thresholds, new compact per-layer shapes and instantaneous controls; no tolerance relaxation.'})
if __name__=='__main__':main()
