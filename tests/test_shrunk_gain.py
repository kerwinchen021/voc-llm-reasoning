import unittest
import numpy as np
from scripts.shrunk_gain_control import reliability


class ShrinkReliabilityTests(unittest.TestCase):
    def test_uninformative_or_reversed_prediction_reverts_to_mean(self):
        x=np.tile(np.array([-1.,1.])[:,None],(1,4))
        np.testing.assert_array_equal(reliability(x,-x,'per_action'),np.zeros(4))
        np.testing.assert_array_equal(reliability(np.zeros_like(x),x,'global'),np.zeros(4))

    def test_partial_reliability_is_estimated_without_amplifying(self):
        x=np.tile(np.array([-1.,1.])[:,None],(1,4))
        np.testing.assert_allclose(reliability(x,.25*x,'global'),.25)
        np.testing.assert_array_equal(reliability(x,2*x,'per_action'),np.ones(4))


if __name__=='__main__':unittest.main()
