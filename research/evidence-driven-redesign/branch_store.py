"""Actual CPU paused-branch storage baseline, not a novel factorization or CUDA runtime."""
import numpy as np
class Store:
 def __init__(self,state,conv):self.ancestor=state.copy();self.rootconv=conv.copy();self.leaves={}
 def add(self,key,a,u,v,conv):
  assert key not in self.leaves;self.leaves[key]={'a':a.copy(),'u':u.copy(),'v':v.copy(),'conv':conv.copy()}
 def restore(self,key):
  q=self.leaves[key]
  if 'dense' in q:return q['dense'].copy()
  return self.ancestor*q['a'][:,None,None]+np.einsum('hpl,hln->hpn',q['u'],q['v'],optimize=False)
 def adapt(self):
  # Known current payload only; no future resume frequency or target labels.
  for key,q in self.leaves.items():
   if 'dense' not in q and sum(q[k].nbytes for k in ('a','u','v'))>=self.ancestor.nbytes:
    value=self.restore(key);self.leaves[key]={'dense':value,'conv':q['conv']}
  if all('dense' in q for q in self.leaves.values()):self.ancestor=None;self.rootconv=None
 def buffers(self):return ([self.ancestor,self.rootconv] if self.ancestor is not None else [])+[v for q in self.leaves.values() for v in q.values()]
 def bytes(self):
  unique={}
  for a in self.buffers():
   while isinstance(a.base,np.ndarray):a=a.base
   unique[id(a)]=a.nbytes
  return sum(unique.values())
