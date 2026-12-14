import unittest
import numpy as np
from scripts.plot_gain_study import minimum_cost_at_quality

class MovingQualityTargetTests(unittest.TestCase):
 def test_common_draw_targets_keep_matched_accuracy_condition(self):
  cost=np.array([[1.,1.],[3.,3.]]);accuracy=np.array([[.5,.5],[1.,1.]])
  np.testing.assert_allclose(minimum_cost_at_quality(cost,accuracy,np.array([.5,.75])),[1.,2.])
  np.testing.assert_allclose(minimum_cost_at_quality(cost,accuracy,.75),[2.,2.])
 def test_wrong_draw_count_and_invalid_target_are_rejected(self):
  for target in ([.5,.6,.7],[-.1,.5]):
   with self.assertRaises(ValueError):minimum_cost_at_quality(np.ones((2,2)),np.ones((2,2)),target)

if __name__=='__main__':unittest.main()
