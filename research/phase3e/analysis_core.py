"""Statistics deliberately free of Torch. Independent units are documents/families."""
import numpy as np

def indexed(rows,key='id'):
 result={}
 for r in rows:
  identity=tuple(r[k] for k in key) if isinstance(key,(tuple,list)) else r[key]
  assert identity not in result,('duplicate independent record',identity);result[identity]=r
 return result

def clustered(rows,metric):
 indexed(rows);groups={}
 for r in rows:groups.setdefault(r['family_id'],[]).append(float(r[metric]))
 return {k:float(np.mean(v)) for k,v in groups.items()}

def paired(a,b,metric,cluster=False):
 if cluster:x,y=clustered(a,metric),clustered(b,metric)
 else:x={k:float(r[metric]) for k,r in indexed(a).items()};y={k:float(r[metric]) for k,r in indexed(b).items()}
 assert x.keys()==y.keys(),'unpaired units';keys=sorted(x);return np.asarray([x[k]-y[k] for k in keys])

def estimate(values,seed=930617,draws=10000,alpha=.05,one_sided=False):
 v=np.asarray(values,dtype=float);assert v.ndim==1 and len(v)>0 and np.isfinite(v).all();rng=np.random.default_rng(seed);means=v[rng.integers(0,len(v),(draws,len(v)))].mean(1);q=[alpha,1-alpha] if one_sided else [alpha/2,1-alpha/2]
 return {'units':len(v),'mean':float(v.mean()),'variance':float(v.var(ddof=1)) if len(v)>1 else 0.,'ci':np.quantile(means,q).tolist(),'alpha':alpha,'bootstrap_draws':draws,'one_sided_bounds':one_sided}

def spearman(a,b):
 def rank(x):
  x=np.asarray(x);order=np.argsort(x,kind='stable');r=np.empty(len(x),float);j=0
  while j<len(x):
   k=j+1
   while k<len(x) and x[order[k]]==x[order[j]]:k+=1
   r[order[j:k]]=(j+k-1)/2;j=k
  return r
 x,y=rank(np.ravel(a)),rank(np.ravel(b))
 return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else 0.
