"""Fixed-token F/L/A state-rank debt. Local replay never propagates into saved inputs."""
import argparse,gc
from common import *
from state_runtime import *
from selection import calibration,head_selection
from gate import compare
from mamba_ssm.utils.generation import InferenceParams

def measured(fn):
 torch.cuda.synchronize();start=time.perf_counter();v=fn();torch.cuda.synchronize();return v,time.perf_counter()-start

def plans(model,full,bases,name):
 if name.startswith('head'):
  key='joint' if 'joint' in name else 'gradient';return make_tiers(model,heads=head_selection(key,18)),None
 rank=112 if '112' in name else 64 if '64' in name else 96;selected=[int(name.rsplit('layer',1)[1])] if 'layer' in name else list(range(24));qs=[];complements=[];eye=torch.eye(128,device='cuda');coords=json.loads((ROOT/'results/phase3g/ghost2-calibration-v1/mappings.json').read_text())['96']['coordinates'] if name.startswith('coordinate') else None
 for i,t in enumerate(full):
  if i not in selected:qs.append(None);complements.append(None);continue
  if coords is not None:
   kept=coords[i];lost=[j for j in range(128) if j not in kept];qs.append(eye[:,kept]);complements.append(eye[:,lost])
  else:
   q=bases[bases.get('_basis_key','q_dt')][i].to('cuda');qs.append(q[:,:rank]);complements.append(q[:,rank:])
 return [t.share_q(q) for t,q in zip(full,qs)],complements

def losses(y,labels,reference):
 a=nn.functional.cross_entropy(y[0].float(),labels,reduction='none').double();b=nn.functional.cross_entropy(reference[0].float(),labels,reduction='none').double();p=reference[0].float().log_softmax(-1);q=y[0].float().log_softmax(-1);kl=(p.exp()*(p-q)).sum(-1).double();agree=(y[0].argmax(-1)==reference[0].argmax(-1)).double();return {str(w):{'nll':float(a[:w].mean()),'full_nll':float(b[:w].mean()),'delta_nll':float((a-b)[:w].mean()),'kl_full_candidate':float(kl[:w].mean()),'top1_agreement':float(agree[:w].mean())} for w in (1,8,32,128)}

def partial_replay(trace,full,offset,tail=32):
 r=StateSession(full)
 for i,tier in enumerate(full):
  h=torch.cat(trace[i],dim=1);cv,ss=tier.allocate(h)
  if h.shape[1]>tail:
   warm=h[:,-tail-tier.d_conv+1:-tail];tier.scan(warm,cv,ss);ss.zero_();h=h[:,-tail:]
  tier.scan(h,cv,ss);r.cache[i]=(cv,ss)
 r.params.seqlen_offset=offset;return r

def decomposition(actual,local,reference):
 out=[]
 for i in range(24):
  row={'layer':i}
  for j,key in enumerate(('conv','ssm')):
   a,l,f=[s.cache[i][j].double().flatten() for s in (actual,local,reference)];u=a-l;v=l-f;tot=a-f;den=f.square().sum().clamp_min(1e-30);cross=2*torch.dot(u,v);row[key]={'local_relative_l2':float((u.square().sum()/den).sqrt()),'trajectory_relative_l2':float((v.square().sum()/den).sqrt()),'total_relative_l2':float((tot.square().sum()/den).sqrt()),'cross_term_over_full_squared':float(cross/den),'cosine_local_trajectory':float(torch.dot(u,v)/(u.norm()*v.norm()).clamp_min(1e-30)),'squared_identity_residual':float((tot.square().sum()-u.square().sum()-v.square().sum()-cross).abs()/den)}
  out.append(row)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--role',choices=['discovery','confirmation'],default='discovery');p.add_argument('--basis-key',choices=['q','q_dt'],default='q_dt');a=p.parse_args();data='results/phase3g/data-v2';extra=[data+f'/language-{a.role}.jsonl','results/phase3g/calibration-v1/bases.pt','results/phase3g/ghost2-calibration-v1/mappings.json','results/phase3g/ghost2-calibration-v1/seal.json','results/phase3g/validation-v2/seal.json','results/phase3e/mappings-v2/mappings.json']
 if a.role=='confirmation':extra+=['research/phase3g/CONFIRMATION_LOCK.json']
 cfg,out=init(a.output,extra,spec={'role':a.role,'basis_key':a.basis_key,'scope':'Teacher-forced natural fixed-token state-rank debt, diagnostic input logging included in gap timing'});assert json.loads((ROOT/'results/phase3g/validation-v2/summary.json').read_text())['status']=='PASS';master=load_model(cfg['model']).requires_grad_(False);model=attach_state(master);full=make_tiers(model);bases=calibration();bases['_basis_key']=a.basis_key;guard=Guard();source=rows(data+f'/language-{a.role}.jsonl');source=source[:4] if a.role=='discovery' else source;cases=['bass96-all','coordinate96-all','head-gradient18','head-joint18'];cases+=['bass112-all','bass64-all','bass96-layer0','bass96-layer12','bass96-layer23'] if a.role=='discovery' else [];records=[];gates=[];states=[];recoveries=[]
 if a.role=='confirmation':
  lock=json.loads((ROOT/'research/phase3g/CONFIRMATION_LOCK.json').read_text());assert a.basis_key==lock['basis_key'];assert cases==lock['dynamic_cases'];assert len(source)==lock['dynamic_documents']
 for row in source:
  ids=torch.tensor(row['tokens'],device='cuda')[None];n,w=128,128
  for gap in ([32,128] if a.role=='discovery' else [128]):
   guard.check();prefix=StateSession(full);prefix.feed(model,ids[:,:n]);
   def full_gap():
    r=prefix.branch();r.feed(model,ids[:,n:n+gap]);return r
   fend,full_gap_seconds=measured(full_gap);
   def full_history():
    r=StateSession(full);r.feed(model,ids[:,:n+gap]);return r
   raw,full_history_seconds=measured(full_history);rawcheck=[compare(t,fend.cache[i][j],TOL) for i,pair in raw.cache.items() for j,t in enumerate(pair)];
   fpost=fend.branch();fy=fpost.feed(model,ids[:,n+gap:n+gap+w]);native=InferenceParams(4096,1);native_all=master(ids[:,:n+gap+w],inference_params=native).logits;ny=native_all[:,n+gap:];nativegap=InferenceParams(4096,1);master(ids[:,:n+gap],inference_params=nativegap,num_last_tokens=1);checks=[compare(fy,ny,TOL),*rawcheck]+[compare(t,native.key_value_memory_dict[i][j],TOL) for i,pair in fpost.cache.items() for j,t in enumerate(pair)]+[compare(t,nativegap.key_value_memory_dict[i][j],TOL) for i,pair in fend.cache.items() for j,t in enumerate(pair)];ok=all(c['pass'] for c in checks);gates.append({'id':row['id'],'gap':gap,'kind':'native_full_noop','pass':ok,'checks':checks});write(out/'gates.json',gates)
   if not ok:continue
   labels=ids[0,n+gap+1:n+gap+w+1];assert len(labels)==w
   for name in cases:
    if gap==32 and name not in cases[:4]:continue
    guard.check();tiers,comp=plans(model,full,bases,name);actual,down_seconds=measured(lambda:transform(prefix,tiers));
    def snapshot_dormant():
     stored={}
     for i,tier in enumerate(tiers):
      if tier.q is not None:stored[i]=prefix.cache[i][1]@comp[i]
      elif tier.nheads!=tier.original_nheads:stored[i]=prefix.cache[i][1][:,[h for h in range(tier.original_nheads) if h not in tier.head_ids.tolist()]].clone()
     return stored
    dormant_before_gap,dormant_snapshot_seconds=measured(snapshot_dormant);trace={};actual.trace=trace;decays={};originals={}
    for i,tier in enumerate(tiers):
     originals[i]=tier._project
     def project(h,i=i,orig=originals[i],tier=tier):
      z,raw,dt=orig(h);log=nn.functional.softplus(dt.float()+tier.dt_bias).double();log=log.sum(1) if log.ndim==3 else log;decays[i]=torch.exp(log*tier.A.double()).float();return z,raw,dt
     tier._project=project
    try:gap_y,gap_seconds=measured(lambda:actual.feed(model,ids[:,n:n+gap]))
    finally:
     for i,tier in enumerate(tiers):tier._project=originals[i]
     actual.trace=None
    local,local_seconds=measured(lambda:local_replay(model,prefix,trace,full));local.params.seqlen_offset=actual.offset;aa,up_seconds=measured(lambda:transform(actual,full));gap_quality=losses(gap_y,ids[0,n+1:n+gap+1],native_all[:,n:n+gap])['128'];gap_quality['tokens']=gap;retained=[]
    for i,tier in enumerate(tiers):
     expected=local.cache[i][1]
     if tier.nheads!=tier.original_nheads:expected=expected[:,tier.head_ids]
     if tier.q is not None:expected=expected@tier.q
     retained.append(compare(actual.cache[i][1],expected,TOL));retained.append(compare(aa.cache[i][0],local.cache[i][0],TOL))
    passed=all(c['pass'] for c in retained);gates.append({'id':row['id'],'gap':gap,'case':name,'kind':'fixed_local_consistency','pass':passed,'checks':retained});write(out/'gates.json',gates)
    if not passed:continue
    states.append({'id':row['id'],'case':name,'gap':gap,'layers':decomposition(aa,local,fend)});write(out/'state-errors.json',states)
    buffers=sum(t.numel()*t.element_size() for chunks in trace.values() for t in chunks);pbuf={i:[torch.cat(chunks,1)[:,-35:].clone()] for i,chunks in trace.items()};partial,partial_seconds=measured(lambda:partial_replay(pbuf,full,actual.offset));recompute=fend.branch();recompute_seconds=full_gap_seconds;rc=[compare(t,fend.cache[i][j],TOL) for i,pair in recompute.cache.items() for j,t in enumerate(pair)];assert all(c['pass'] for c in rc),'Full gap recompute reference failed';branches={'zero_natural':aa,'local_exact':local,'partial32_zero_start':partial,'full_gap_recompute':recompute,'full_history_no_checkpoint':raw}
    dormant=0;freeze=aa.branch();decay=aa.branch()
    for i,tier in enumerate(tiers):
     if tier.q is not None:
      complement=comp[i];stored=dormant_before_gap[i];dormant+=stored.numel()*stored.element_size();freeze.cache[i][1].add_(stored@complement.T);decay.cache[i][1].add_((stored*decays[i][:,:,None,None])@complement.T)
     elif tier.nheads!=tier.original_nheads:
      missing=[h for h in range(tier.original_nheads) if h not in tier.head_ids.tolist()];stored=dormant_before_gap[i];dormant+=stored.numel()*stored.element_size();freeze.cache[i][1][:,missing]=stored
      # Inactive dt was not computed by Head path: explicitly extra projection Oracle.
      h=torch.cat(trace[i],1);dt=full[i]._project(h)[2];factor=torch.exp(nn.functional.softplus(dt+full[i].dt_bias).double().sum(1)*full[i].A.double()).float();decay.cache[i][1][:,missing]=stored*factor[:,missing,None,None]
    branches.update({'freeze_dormant':freeze,'decay_dormant':decay})
    if a.role=='discovery' and name=='bass96-all' and gap==128:
     conv=aa.branch();ssm=aa.branch()
     for i in range(24):conv.cache[i][0].copy_(fend.cache[i][0]);ssm.cache[i][1].copy_(fend.cache[i][1])
     branches.update({'full_conv_oracle':conv,'full_ssm_oracle':ssm})
     if row['id']==source[0]['id']:
      shadow=prefix.branch()
      for i,tier in enumerate(full):
       h=torch.cat(trace[i],1)
       for t in h.split(1,1):tier.step(t,*shadow.cache[i])
      sg=[compare(t,local.cache[i][j],TOL) for i,pair in shadow.cache.items() for j,t in enumerate(pair)];write(out/'shadow-local-gate.json',{'pass':all(c['pass'] for c in sg),'checks':sg});assert all(c['pass'] for c in sg),'Same-input Shadow vs Local Replay failed'
    for strategy,state in branches.items():
     after=state.branch();y=after.feed(model,ids[:,n+gap:n+gap+w]);records.append({'id':row['id'],'family_id':row['id'],'case':name,'gap':gap,'strategy':strategy,'windows':losses(y,labels,ny),'gap_quality':gap_quality,'active_reduced_cache_bytes':cache_bytes(actual),'dormant_coefficients_bytes':dormant if 'dormant' in strategy else 0,'decay_vector_bytes':sum(v.numel()*v.element_size() for v in decays.values()) if strategy=='decay_dormant' else 0,'checkpoint_bytes_required':cache_bytes(prefix) if strategy in ('local_exact','full_gap_recompute') else 0,'full_local_input_bytes':buffers if strategy=='local_exact' else 0,'partial_input_bytes':sum(t.numel()*t.element_size() for chunks in pbuf.values() for t in chunks) if strategy.startswith('partial') else 0,'actual_ssm_projection_prefix_loss':'zero_natural includes discarded prefix complement; decay_dormant isolates missing gap writes with full-capacity dormant storage','head_inactive_decay_extra_full_projection_oracle':strategy=='decay_dormant' and name.startswith('head')});write(out/'rows.json',records)
    recoveries.append({'id':row['id'],'case':name,'gap':gap,'diagnostic_gap_with_trace_and_decay_seconds':gap_seconds,'downswitch_seconds':down_seconds,'dormant_snapshot_seconds':dormant_snapshot_seconds,'upswitch_zero_lift_seconds':up_seconds,'full_history_no_checkpoint_seconds':full_history_seconds,'full_history_token_log_bytes':ids[:,:n+gap].numel()*ids.element_size(),'local_exact_seconds':local_seconds,'partial32_seconds':partial_seconds,'full_gap_scan_seconds':recompute_seconds,'full_gap_checkpoint_bytes':cache_bytes(prefix),'local_input_bytes':buffers,'scope':'Recovery subroutine times, no claimed end-to-end deployment gain; reference/diagnostic caches coexist.'});write(out/'recovery-costs.json',recoveries);print(row['id'],gap,name,len(records),flush=True);del actual,trace,branches,aa,local,partial,recompute;gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',{'status':'COMPLETE_WITH_REJECTIONS' if any(not r['pass'] for r in gates) else 'PASS','role':a.role,'documents':len(source),'cases':cases,'rows':len(records),'scope':'Fixed-token F/L/A state-rank comparison. Natural zero-lift loses prefix complement; dormant decay stores complement and isolates gap writes. Actual local inputs exist but full logging/clean checkpoint costs charged; Full component replacement is Oracle. Rejected input/control rows never replaced.'});seal(out)
if __name__=='__main__':main()
