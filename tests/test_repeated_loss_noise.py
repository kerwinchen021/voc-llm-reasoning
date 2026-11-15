import itertools
import unittest

import numpy as np

from scripts.repeated_loss_noise import decompose


class RepeatedNoiseTests(unittest.TestCase):
    def test_exact_bernoulli_enumeration_recovers_prediction_risks(self):
        # Enumerate all two-repeat STOP/CONTINUE outcomes, not a Monte Carlo fixture.
        stop_probability,continue_probability=.7,.4
        prediction,reference=.1,-.2
        totals=np.zeros(3)
        for bits in itertools.product((0,1),repeat=4):
            pairs=np.asarray(bits).reshape(2,2)
            probabilities=np.array([stop_probability,continue_probability])
            weight=np.prod(np.where(pairs,probabilities,1-probabilities))
            differences=(pairs[:,1]-pairs[:,0])[None,:,None]
            result=decompose(np.array([[prediction]]),np.array([[reference]]),differences)
            totals+=weight*np.array([result['noise_corrected_mse'],result['reference_noise_corrected_mse'],result['paired_mse_difference']])
        truth=continue_probability-stop_probability
        np.testing.assert_allclose(totals,[(prediction-truth)**2,(reference-truth)**2,(prediction-truth)**2-(reference-truth)**2],atol=1e-12)

    def test_no_clipping_of_negative_unbiased_estimate(self):
        r=decompose(np.zeros((1,1)),np.zeros((1,1)),np.array([[[-1.],[1.]]]))
        self.assertEqual(r['noise_corrected_mse'],-1.)
        self.assertEqual(r['paired_mse_difference'],0.)

    def test_single_repeat_has_no_unbiased_sample_variance(self):
        with self.assertRaisesRegex(ValueError,'two repeats'):
            decompose(np.zeros((1,1)),np.zeros((1,1)),np.zeros((1,1,1)))


if __name__=='__main__':unittest.main()
