"""Exercise independent-unit and rejection handling, not the model implementation."""
import importlib.util,unittest
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'research/phase3g/analyze.py';spec=importlib.util.spec_from_file_location('g_analysis',p);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
class IndependentUnits(unittest.TestCase):
 def test_duplicate_is_error(self):
  with self.assertRaises(AssertionError):g.cluster([{'id':'x','nll':1},{'id':'x','nll':2}],'nll')
 def test_two_variants_are_one_unit(self):
  a=[{'id':'f/0','family_id':'f','correct':1},{'id':'f/1','family_id':'f','correct':0}];b=[{**r,'correct':0} for r in a];np.testing.assert_array_equal(g.paired(a,b,'correct'),[.5])
 def test_unpaired_is_error(self):
  with self.assertRaises(AssertionError):g.paired([{'id':'a','nll':1}],[{'id':'b','nll':1}],'nll')
 def test_rejection_uses_common_complete_families(self):
  rs=[]
  for fam in ('f0','f1'):
   for case in ('bass96-all','coordinate96-all','head-joint18'):
    for strategy in ('zero_natural','local_exact','partial32_zero_start','full_gap_recompute'):
     for v in (0,1):
      if (fam,case,strategy,v)==('f0','head-joint18','local_exact',1):continue
      rs.append({'id':fam+'/'+str(v),'family_id':fam,'variant':v,'case':case,'task':'color','strategy':strategy,'correct':1,'answer_nll':.2,'logit_contrast':2,'full':{'correct':1,'answer_nll':.1,'logit_contrast':3}})
  old=g.read;g.read=lambda p:rs if p.endswith('/rows.json') else [] if p.endswith('/gates.json') else {'status':'PASS'}
  try:result=g.memory_dynamic('fake')
  finally:g.read=old
  self.assertEqual(len(result['cells']),12);self.assertTrue(all(r['complete_families']==1 and r['rows']==2 for r in result['cells']))
 def test_public_projection_removes_per_input_costs(self):
  r={'dynamic':{'x':{'recovery_costs':[{'id':'doc','gap':128,'case':'a','full_gap_scan_seconds':.1},{'id':'doc','gap':128,'case':'b','full_gap_scan_seconds':.1}]}},'head_axis_control':{'curves':[{'per_document_delta_nll':[1,2],'mean_delta_nll':1.5}]}}
  q=g.public_projection(r);self.assertNotIn('recovery_costs',q['dynamic']['x']);self.assertEqual(q['dynamic']['x']['recovery_cost_summary']['unique_full_gap_reference']['records'],1);self.assertNotIn('per_document_delta_nll',q['head_axis_control']['curves'][0]);self.assertIn('recovery_costs',r['dynamic']['x'])
 def test_identical_paired_bootstrap(self):
  e=g.estimate(np.zeros(64),alpha=.05/4);self.assertEqual(e['ci'],[0,0]);self.assertEqual(e['units'],64)
if __name__=='__main__':unittest.main()
