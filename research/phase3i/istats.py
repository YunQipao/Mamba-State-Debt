"""Portable frozen statistics, gap-only matching and small grouped-CV ridge references."""
import numpy as np
SEED=1208109
OBS=['gap_nll','gap_entropy','gradient_rank_proxy','active_state_energy','compression_fraction','affected_layer_fraction','layer_position']
DAMAGE=OBS+['gap_delta_nll','gap_kl']
STATE=DAMAGE+['total_l2','full_state_energy']
MECH=STATE+['write_trajectory_l2','prefix_decay_trajectory_l2','readout_trajectory_l2','C_trajectory_l2','cross_term','trajectory_l2']
SETS={'observed':OBS,'damage_oracle':DAMAGE,'state_oracle':STATE,'mechanistic_oracle':MECH}
def boot(v,alpha=.05,one=False):
 v=np.asarray(v,float);assert v.size>0;rng=np.random.default_rng(SEED);means=v[rng.integers(0,len(v),(10000,len(v)))].mean(1);q=alpha if one else alpha/2;return {'mean':float(v.mean()),'ci':[float(np.quantile(means,q)),float(np.quantile(means,1-q))],'units':len(v),'alpha':alpha,'one_sided':one}
def xarray(records,features):
 x=np.asarray([[r['features'][k] for k in features] for r in records],float);assert np.isfinite(x).all();return np.sign(x)*np.log1p(np.abs(x))
def fit(x,y,alpha):
 mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1;z=(x-mu)/sd;ym=float(y.mean());coef=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-ym));return {'mean':mu.tolist(),'scale':sd.tolist(),'coef':coef.tolist(),'intercept':ym,'alpha':alpha}
def predict(model,x):return (x-np.asarray(model['mean']))/np.asarray(model['scale'])@np.asarray(model['coef'])+model['intercept']
def train(records):
 docs=sorted({r['id'] for r in records});assert len(docs)>=18;rng=np.random.default_rng(SEED);rng.shuffle(docs);fold={d:i%5 for i,d in enumerate(docs)};ys=np.asarray([r['windows']['8']['delta_nll'] for r in records]);out={}
 for name,features in SETS.items():
  x=xarray(records,features);cv={}
  for alpha in (.1,1,10):
   costs=[]
   for k in range(5):
    tr=np.asarray([fold[r['id']]!=k for r in records]);te=~tr;m=fit(x[tr],ys[tr],alpha);p=predict(m,x[te]);te_rows=[r for r,b in zip(records,te) if b];costs.extend([np.mean([(pp-yy)**2 for pp,yy,r in zip(p,ys[te],te_rows) if r['id']==d]) for d in docs if fold[d]==k])
   cv[str(alpha)]=float(np.mean(costs))
  alpha=min((.1,1,10),key=lambda a:(cv[str(a)],-a));out[name]={'features':features,'transform':'signed_log1p_then_discovery_standardization','model':fit(x,ys,alpha),'document_grouped_cv_mse':cv}
 means={c:float(np.mean([r['windows']['8']['delta_nll'] for r in records if r['case']==c])) for c in sorted({r['case'] for r in records})};out['configuration_mean']={'means':means,'fallback':float(ys.mean()),'scope':'Discovery-only future mean, no Confirmation labels or future inputs.'};return {'models':out,'documents':len(docs),'rows':len(records),'prediction_alpha':.05/4,'rmse_practical_margin':.05,'scope':'Offline mechanism explanation only, no deployable risk model.'}

def gap_matching(records,cases):
 # Deliberately never read any windows, future feature or answer field.
 index={(r['id'],r['case']):r for r in records};byid={c['id']:c for c in cases};ids=sorted({r['id'] for r in records});allpairs=[];selected=[]
 groups=[('same_cache_head_stateonly',[c['id'] for c in cases if c['kind']=='head'],[c['id'] for c in cases if c['kind']=='stateonly'],True),('same_cache_D_gain',[c['id'] for c in cases if c['kind']=='D'],[c['id'] for c in cases if c['kind']=='gain'],True),('quality_only_cross_axis',[c['id'] for c in cases if c['kind'] in ('head','stateonly')],[c['id'] for c in cases if c['kind'] in ('bass','coordinate')],False)]
 for family,aa,bb,require_cache in groups:
  candidates=[]
  for a in aa:
   for b in bb:
    common=[d for d in ids if (d,a) in index and (d,b) in index]
    if len(common)<18:continue
    va=np.asarray([index[d,a]['gap_delta_nll'] for d in common]);vb=np.asarray([index[d,b]['gap_delta_nll'] for d in common]);diff=va-vb;cache_equal=all(index[d,a]['active_cache_bytes']==index[d,b]['active_cache_bytes'] for d in common);kl=abs(np.mean([index[d,a]['gap_kl']-index[d,b]['gap_kl'] for d in common]));eligible=(not require_cache or cache_equal) and abs(diff.mean())<=.025 and diff.std(ddof=1)<=.20 and min(va.mean(),vb.mean())>=.05 and np.mean(abs(diff)<=.15)>=.5;r={'family':family,'a':a,'b':b,'eligible':bool(eligible),'documents':len(common),'gap_delta_a':float(va.mean()),'gap_delta_b':float(vb.mean()),'gap_difference':float(diff.mean()),'gap_paired_sd':float(diff.std(ddof=1)),'fraction_abs_difference_le_.15':float(np.mean(abs(diff)<=.15)),'gap_KL_difference':float(kl),'same_actual_cache':cache_equal};allpairs.append(r)
    if eligible:candidates.append(r)
  if candidates:selected.append(min(candidates,key=lambda r:(abs(r['gap_difference']),r['gap_KL_difference'],r['a'],r['b'])))
  else:selected.append({'family':family,'status':'NOT_MATCHED','reason':'No pair satisfies all predeclared gap-only support/tolerance/cache rules; no extra grid or Confirmation filtering.'})
 return {'pairs':selected,'all_candidate_pairs':allpairs,'scope':'Configuration selection accesses gap-only fields; no future loss/answer input.'}
