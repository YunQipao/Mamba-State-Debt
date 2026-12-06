"""Guard against pseudoreplication and duplicate/resume inflation."""
import importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).parents[1]/'research/phase3e/analysis_core.py';s=importlib.util.spec_from_file_location('phase3e_stats',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_family_is_statistical_unit():
 rows=[{'id':f'{f}/{v}','family_id':str(f),'correct':v} for f in range(2) for v in range(2)]
 assert m.clustered(rows,'correct')=={'0':.5,'1':.5}
 assert len(m.paired(rows,[{**r,'correct':0} for r in rows],'correct',True))==2

def test_duplicate_resume_is_rejected():
 row={'id':'a','family_id':'a','correct':1}
 try:m.clustered([row,row],'correct')
 except AssertionError:pass
 else:raise AssertionError('duplicate accepted')

def test_paired_bootstrap_constant_effect():
 r=m.estimate(np.ones(128),draws=1000);assert r['mean']==1 and r['ci']==[1,1]

def test_tied_rank_is_not_arbitrary_id_order():
 assert abs(m.spearman([0,0,1,1],[0,0,1,1])-1)<1e-12

def test_same_document_distinct_task_records_do_not_collide():
 rows=[{'id':'doc','intervention':'head','task':'wiki','nll':1.},
       {'id':'doc','intervention':'head','task':'trajectory_shadow','delta_nll':.2}]
 index=m.indexed(rows,key=('intervention','id','task'))
 assert len(index)==2 and index[('head','doc','wiki')]['nll']==1.

if __name__=='__main__':
 for name,fn in list(globals().items()):
  if name.startswith('test_'):fn()
 print('5 statistics checks passed (standalone runner; pytest optional).')
