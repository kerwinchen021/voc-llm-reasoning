import unittest

import numpy as np

from scripts.analyze_batch_tradeoff import bounded_fit, groups, interval, one_dimensional
from scripts.measure_batch_voc import configurations


class BatchTradeoffAnalysisTests(unittest.TestCase):
    def test_infeasible_bootstrap_draws_prevent_unconditional_interval(self):
        result = interval([1., np.nan, 3.])
        self.assertIsNone(result['bootstrap_95'])
        self.assertAlmostEqual(result['feasible_resample_fraction'], 2/3)

    def test_accuracy_only_remains_in_strong_baseline_pool(self):
        points = [{'configuration_id': c['configuration_id']} for c in configurations()]
        suite = groups(points)
        self.assertEqual(len(suite['Batch VoC']), 24)
        self.assertEqual(len(suite['Accuracy only']), 1)
        self.assertEqual(len(suite['All baselines']), 35)
        self.assertTrue(set(suite['Accuracy only']).issubset(suite['All baselines']))
        self.assertFalse(set(suite['Batch VoC']) & set(suite['All baselines']))

    def test_matched_frontiers_interpolate_only_feasible_expected_mixtures(self):
        points = [{'cost': 1., 'accuracy': .5}, {'cost': 3., 'accuracy': .9}]
        values = one_dimensional(points, 'cost', [.4, .7, .95], inverse=True)
        np.testing.assert_allclose(values[:2], [1., 2.])
        self.assertTrue(np.isnan(values[2]))
        values = one_dimensional(points, 'cost', [.5, 2., 4.])
        self.assertTrue(np.isnan(values[0])); np.testing.assert_allclose(values[1:], [.7, .9])

    def test_bounded_fit_keeps_zero_and_perfect_accuracy_finite(self):
        curve = bounded_fit([1, 2, 3, 4, 5], [0, .3, .5, .8, 1.], 64, 1., np.linspace(1, 5, 20))
        self.assertTrue(np.isfinite(curve).all())
        self.assertTrue(((curve > 0) & (curve < 1)).all())


if __name__ == '__main__':
    unittest.main()
