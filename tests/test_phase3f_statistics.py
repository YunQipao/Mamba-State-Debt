"""Scientific unit contracts; no mirrored implementation test suite."""
import importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).parents[1]/'research/phase3f/analyze.py';s=importlib.util.spec_from_file_location('fstats',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_family_variants_are_not_independent():
 r=[{'id':f'f{f}/v{v}','family_id':f'f{f}','correct':v} for f in range(3) for v in range(2)];assert len(m.cluster(r,'correct'))==3
 assert len(m.paired(r,[{**x,'correct':0} for x in r],'correct'))==3

def test_duplicate_resume_refused():
 r={'id':'a','family_id':'f','correct':1}
 try:m.cluster([r,r],'correct')
 except AssertionError:pass
 else:raise AssertionError('duplicate accepted')

def test_missing_paired_family_refused():
 a=[{'id':'a','family_id':'a','correct':1}];b=[{'id':'b','family_id':'b','correct':1}]
 try:m.paired(a,b,'correct')
 except AssertionError:pass
 else:raise AssertionError('unpaired families accepted')

def test_query2_not_mixed_with_primary():
 r=[{'id':str(q),'model':'m','task':'color','delay':128,'query_number':q} for q in (1,2)];assert len(m.subset(r,'m','color',128))==1

def test_bootstrap_fixed_effect():
 x=m.estimate(np.ones(128));assert x['units']==128 and x['mean']==1 and x['ci']==[1,1]
if __name__=='__main__':
 for k,f in list(globals().items()):
  if k.startswith('test_'):f()
 print('5 Phase3F statistical contracts PASS')
