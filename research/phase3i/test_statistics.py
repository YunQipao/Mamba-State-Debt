"""Portable tests of independent units, future-blind selection and frozen prediction math."""
import copy,json,unittest
from pathlib import Path
import numpy as np
from istats import boot,gap_matching,fit,predict
class StatisticsTests(unittest.TestCase):
 def test_zero_cluster_effect(self):self.assertEqual(boot([0]*24)['ci'],[0,0])
 def test_future_does_not_select(self):
  cases=[{'id':'a','kind':'head'},{'id':'b','kind':'stateonly'}];r=[{'id':str(i),'case':c,'gap_delta_nll':.1,'gap_kl':.02,'active_cache_bytes':99,'windows':{'8':i*1000}} for i in range(24) for c in ('a','b')];before=gap_matching(r,cases);q=copy.deepcopy(r)
  for x in q:x['windows']['8']=-1e9;x['future_answer']='tampered'
  self.assertEqual(before,gap_matching(q,cases))
 def test_cache_is_real_constraint(self):
  cases=[{'id':'a','kind':'head'},{'id':'b','kind':'stateonly'}];r=[{'id':str(i),'case':c,'gap_delta_nll':.1,'gap_kl':.02,'active_cache_bytes':99+(c=='b')} for i in range(24) for c in ('a','b')];self.assertEqual(gap_matching(r,cases)['pairs'][0]['status'],'NOT_MATCHED')
 def test_prediction_scalar_reference(self):
  rng=np.random.default_rng(31);x=rng.normal(size=(33,7));y=rng.normal(size=33);m=fit(x,y,1);out=predict(m,x);ref=np.asarray([sum((row[j]-m['mean'][j])/m['scale'][j]*m['coef'][j] for j in range(7))+m['intercept'] for row in x]);np.testing.assert_allclose(out,ref,atol=1e-12,rtol=1e-12)
 def test_lock_all_finite(self):
  p=Path(__file__).with_name('PREDICTION_LOCK.json');d=json.loads(p.read_text());
  for n,m in d['models'].items():
   if n!='configuration_mean':self.assertTrue(np.isfinite(np.asarray(m['model']['coef'])).all());self.assertGreater(min(m['model']['scale']),0)
if __name__=='__main__':unittest.main()
