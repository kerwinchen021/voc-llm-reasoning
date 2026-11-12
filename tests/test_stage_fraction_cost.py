import unittest
import numpy as np
from scripts.joint_actions_v2 import ACTION_IDS,SPECS
from scripts.batch_tail_cost import features as proxy_features
from scripts.stage_fraction_cost import features,fit_fractions,fractions
from scripts.restart_risk_policy import inflate


class StageFractionTests(unittest.TestCase):
 def values(self):
  return [{a:dict(probability=.5,action_tokens=700.,submitted_tokens=1000.,inference_calls=1 if a=='STOP' else 2,
      tool_calls=int(a=='VERIFY512'),continuation_fraction=min(SPECS[a][1],699)/700) for a in ACTION_IDS} for _ in range(8)]

 def test_proxy_is_recovered_when_share_equals_original_proxy(self):
  v=self.values();ps=np.array([[0,1,2,3,4,5],[5,4,3,2,1,0]],np.int8)
  np.testing.assert_allclose(features(v[:6],ps),proxy_features(v[:6],ps,'tail'),atol=1e-14)

 def test_continuation_and_finalization_conserve_frozen_total(self):
  v=self.values()
  for row in v:row['CONTINUE512']['continuation_fraction']=.2
  x=features(v,np.full((1,8),2,np.int8))[0]
  self.assertAlmostEqual(x[11]*1024,140.);self.assertAlmostEqual(x[13]*1024,560.)
  self.assertAlmostEqual(x[11]+x[13],x[1]);self.assertEqual(v[0]['CONTINUE512']['action_tokens'],700.)

 def test_tail_inflation_recomputes_stage_lengths_instead_of_reusing_stale_lengths(self):
  v=self.values();ps=np.full((1,8),2,np.int8)
  for row in v:row['CONTINUE512']['continuation_fraction']=.2
  tail={a:dict(ratio=1.5,additive=0.) for a in ACTION_IDS};x=features(inflate(v,tail),ps)[0]
  self.assertAlmostEqual(x[11]*1024,210.);self.assertAlmostEqual(x[13]*1024,840.)

 def test_unobserved_action_uses_proxy_without_imputed_fraction_labels(self):
  v=self.values();items=[dict(state={'problem_id':str(i)}) for i in range(8)]
  target={str(i):{'STOP':0.,'CONTINUE512':.2} for i in range(8)}
  model=fit_fractions(items,v,np.zeros((8,4)),target,kind='constant',alpha=1000.,old_ids=set())
  self.assertIsNone(model['heads']['VERIFY512'])
  actual=fractions(model,[r['state'] for r in items],v,np.zeros((8,4)))
  self.assertEqual(actual[0]['STOP']['continuation_fraction'],0.)
  self.assertAlmostEqual(actual[0]['CONTINUE512']['continuation_fraction'],1.6/9.)
  for a in ACTION_IDS:
   for field in ('probability','action_tokens','submitted_tokens'):self.assertEqual(actual[0][a][field],v[0][a][field])


if __name__=='__main__':unittest.main()
