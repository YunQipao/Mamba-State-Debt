"""CPU contracts for paired bootstrap, family grouping and standard-library safety."""
import sys,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
assert Path(importlib.util.find_spec('queue').origin).parent!=HERE,'Research script shadows stdlib queue'
from analyze import boot
import numpy as np
assert boot([0.]*17)['ci']==[0.,0.]
assert boot([.125]*32,.05/16,True)['mean']==.125
assert boot([.125]*32,.05/16,True)['ci']==[.125,.125]
a=boot([-.5,0,.5]*9,.05/18);b=boot([-.5,0,.5]*9,.05/18);assert a==b and a['units']==27
# Two exchanged variants form one unit; duplication is not double the sample size.
groups={'f0':[1,0],'f1':[-1,0],'f2':[0,0]};effect=boot([np.mean(v) for v in groups.values()]);assert effect['units']==3 and effect['mean']==0
assert effect['ci'][0]<=0<=effect['ci'][1]
print('6 CPU statistical/import contracts PASS; no CUDA context or scientific results')
