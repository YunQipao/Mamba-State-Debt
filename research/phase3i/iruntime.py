"""Controlled existing path interventions; no learned recovery or new pruning rule."""
from icommon import *
from h_runtime import StateTier,StateSession,make_tiers,attach_state,transform,local_replay,cache_bytes,check_pairs,HeadStateOnly,PathControl,CompactScanWorkspace
from selection import calibration,allocation
from dynamic import losses
from causal_conv1d import causal_conv1d_fn
from torch.nn import functional as F
BASES={}
def basis(model):
 if model not in BASES:BASES[model]=calibration() if model=='mamba2-130m' else torch.load(ROOT/'results/phase3h/basis-370-v1/bases.pt',map_location='cpu',weights_only=False)
 return BASES[model]
def region(c,n):
 return list(range(n)) if c['region']=='all' else list(range(n//2)) if c['region']=='first' else list(range(n//4,3*n//4)) if c['region']=='middle' else list(range(n//2,n))
class DScale(StateTier):
 def __init__(self,m,selected,dose):
  super().__init__(m);mask=torch.full_like(self.D,dose);mask[selected]=1;self.D=self.D*mask
class OutputGain(StateTier):
 def __init__(self,m,gain):super().__init__(m);self.gain=gain
 def _readout(self,y,z):return super()._readout(y,z)*self.gain
class StateOnlyDose(HeadStateOnly):
 def __init__(self,m,selected,dose):
  super().__init__(m,selected,True);mask=torch.full_like(self.full_D,dose);mask[self.selected]=1;self.full_D=self.full_D*mask

def make_case(model,c,model_name='mamba2-130m'):
 layers=model.backbone.layers;full=make_tiers(model);active=set(region(c,len(full)));kind=c['kind'];order=orders(model_name)
 if kind=='protected':
  assert model_name=='mamba2-130m';b=basis(model_name);protected=json.loads((ROOT/'results/phase3g/spar-weighted112-v1/summary.json').read_text())['protected_layers'];ranks=allocation(b['singular_values_dt'],112,protected,protected_rank=128);result=[t.share_q(q[:,:r].to('cuda').contiguous()) for t,q,r in zip(full,b['q_dt'],ranks)]
  for t in result:t.__class__=CompactScanWorkspace
  return result
 for i in active:
  m=layers[i].mixer;selected=sorted(order[i][:round(m.nheads*c.get('fraction',1))])
  if kind=='head':full[i]=StateTier(m,heads=selected)
  elif kind=='stateonly':full[i]=StateOnlyDose(m,selected,c.get('d_keep',1))
  elif kind=='D':full[i]=DScale(m,selected,c['d_keep'])
  elif kind=='gain':full[i]=OutputGain(m,c['gain'])
  elif kind=='norm':full[i]=PathControl(m,selected,'selectednorm')
  elif kind in ('bass','coordinate'):
   q=basis(model_name)['q_dt'][i] if kind=='bass' else torch.eye(128);full[i]=full[i].share_q(q[:,:c['rank']].to('cuda').contiguous())
  elif kind!='full':raise ValueError(kind)
 return full

def local_signals(t,hidden,pair):
 z,raw,dt=t._project(hidden);history=torch.cat((pair[0],raw.transpose(1,2)),dim=-1).contiguous();values=causal_conv1d_fn(history,t.conv_weight,t.conv_bias,activation=t.activation)[...,t.d_conv:].transpose(1,2);x,b,c=t._split_conv(values);dt=F.softplus(dt+t.dt_bias);rates=dt*t.A;decay=torch.exp(rates.double().sum(1));return z,x,b,c,dt,decay,rates

def metrics(a,l,f,prefix,trace,fulltrace,full,config,model_name,check_reference=False):
 layers=[];references=[]
 for i,t in enumerate(full):
  av,lv,fv=[s.cache[i][1].double() for s in (a,l,f)];cv=[s.cache[i][0].double() for s in (a,l,f)];p=prefix.cache[i][1].double();u=av-lv;v=lv-fv;total=av-fv;den=fv.square().sum().clamp_min(1e-30);cross=2*(u*v).sum();h=torch.cat(trace[i],1);fh=torch.cat(fulltrace[i],1);zz,x,b,c,dt,d,rates=local_signals(t,h,prefix.cache[i]);fz,fx,fb,fc,fdt,fd,frates=local_signals(t,fh,prefix.cache[i]);pd=p*(d-fd)[:,:,None,None];writes=(lv-p*d[:,:,None,None])-(fv-p*fd[:,:,None,None]);identity=(v-pd-writes).norm()/den.sqrt()
  def read(s,x,c,z):
   assert t.groups==1
   y=(s.float()*c[:,-1,0][:,None,None,:]).sum(-1)+t.D[None,:,None]*x[:,-1];return t._readout(y.flatten(1)[:,None],z[:,-1:])
  read_l=read(lv,x,c,zz);read_f=read(fv,fx,fc,fz);rd=(read_l-read_f).double().norm()/read_f.double().norm().clamp_min(1e-30);ce=(c.double()-fc.double()).norm()/fc.double().norm().clamp_min(1e-30)
  row={'layer':i,'local_l2':float(u.norm()/den.sqrt()),'trajectory_l2':float(v.norm()/den.sqrt()),'total_l2':float(total.norm()/den.sqrt()),'cross_term':float(cross/den),'cosine':float((u*v).sum()/(u.norm()*v.norm()).clamp_min(1e-30)),'squared_identity_residual':float((total.square().sum()-u.square().sum()-v.square().sum()-cross).abs()/den),'conv_trajectory_l2':float((cv[1]-cv[2]).norm()/cv[2].norm().clamp_min(1e-30)),'write_trajectory_l2':float(writes.norm()/den.sqrt()),'prefix_decay_trajectory_l2':float(pd.norm()/den.sqrt()),'readout_trajectory_l2':float(rd),'C_trajectory_l2':float(ce),'decay_write_identity':float(identity),'active_state_energy':float(a.cache[i][1].double().square().mean()),'full_state_energy':float(fv.square().mean())};layers.append(row)
  if check_reference and i in (0,len(full)//2,len(full)-1):
   for label,xx,bb,dd,rr,target in [('actual_local',x,b,dt,rates,lv),('full',fx,fb,fdt,frates,fv)]:
    state=p.clone()
    for k in range(xx.shape[1]):state=state*torch.exp(rr[:,k].double())[:,:,None,None]+dd[:,k].double()[:,:,None,None]*xx[:,k].double()[...,None]*bb[:,k,0].double()[:,None,None,:]
    references.append({'layer':i,'trajectory':label,'check':compare(state,target,TOL)})
  del x,b,c,fx,fb,fc,zz,fz,h,fh
 keys=['local_l2','trajectory_l2','total_l2','conv_trajectory_l2','write_trajectory_l2','prefix_decay_trajectory_l2','readout_trajectory_l2','C_trajectory_l2','cross_term','active_state_energy','full_state_energy'];feat={k:sum(r[k] for r in layers)/len(layers) for k in keys};ids=region(config,len(full));severity=1-config.get('fraction',1) if config['kind'] in ('head','stateonly','norm') else 1-config.get('d_keep',1) if config['kind']=='D' else 1-config.get('gain',1) if config['kind']=='gain' else 1-config.get('rank',112)/128
 feat.update(layer_position=sum((i+.5)/len(full) for i in ids)/len(ids),affected_layer_fraction=len(ids)/len(full),compression_fraction=1-sum(t.numel() for pair in a.cache.values() for t in pair[1:])/sum(t.numel() for pair in f.cache.values() for t in pair[1:]),gradient_rank_proxy=(sum(sum((len(o)-o.index(h)) for h in o[round(len(o)*config.get('fraction',1)):]) for i,o in enumerate(orders(model_name)) if i in ids)/sum(sum(range(1,len(o)+1)) for o in orders(model_name))) if config['kind'] in ('head','stateonly','norm','D') else 0,intervention_strength=severity)
 return feat,layers,references
