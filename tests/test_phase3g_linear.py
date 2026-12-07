"""Independent algebra and exact optimizer checks; no CPU stand-in for CUDA gates."""
import ast,heapq,itertools
from pathlib import Path
import numpy as np
rng=np.random.default_rng(1207093);h=rng.normal(size=(3,5,9));q=np.linalg.qr(rng.normal(size=(9,9)))[0];small=h@q[:,:6]
for _ in range(13):
 a=rng.uniform(.3,.99,size=3);u=rng.normal(size=(3,5,1));b=rng.normal(size=(1,1,9));h=a[:,None,None]*h+u*b;small=a[:,None,None]*small+u*(b@q[:,:6]);np.testing.assert_allclose(small,h@q[:,:6],atol=1e-12)
expanded=small@q[:,:6].T;assert np.linalg.norm(h-expanded)>1e-3
q2=np.linalg.qr(rng.normal(size=(9,9)))[0][:,:7];naive=small@q[:,:6].T@q2;lost=(h-expanded)@q2;np.testing.assert_allclose(h@q2,naive+lost,atol=1e-12);assert np.linalg.norm(lost)>1e-3
x=rng.normal(size=70);y=rng.normal(size=70);np.testing.assert_allclose(np.linalg.norm(x+y)**2,np.linalg.norm(x)**2+np.linalg.norm(y)**2+2*x@y)
p=Path(__file__).resolve().parents[1]/'research/phase3g/selection.py';tree=ast.parse(p.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='allocation');scope={'heapq':heapq};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),scope);spectra=[np.sort(rng.uniform(size=5))[::-1] for _ in range(3)];r=scope['allocation'](spectra,3,floor=1);cost=lambda rr:sum((s[k:]**2).sum() for s,k in zip(spectra,rr));best=min(cost(v) for v in itertools.product(range(1,6),repeat=3) if sum(v)==9);np.testing.assert_allclose(cost(r),best);rr=scope['allocation'](spectra,3,protected=[0],floor=1);assert rr[0]==3 and sum(rr)==9
print('5 independent State Dimension algebra/allocation contracts PASS; CUDA gate still required')
