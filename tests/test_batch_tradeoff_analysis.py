import unittest

import numpy as np

from scripts.analyze_batch_tradeoff import bounded_fit, groups, interval, one_dimensional, joint_optimum
from scripts.measure_batch_voc import configurations
from scripts.plot_batch_tradeoff import linked_budget_path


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

    def test_joint_caps_match_analytic_solution_and_keep_dollar_units_stable(self):
        costs, latencies, accuracy = np.array([1., 3., 5.]), [10., 5., 3.], [.5, .9, .95]
        self.assertTrue(np.isnan(joint_optimum(costs, latencies, accuracy, 2., 6.)))
        for scale in (1., .0001):
            self.assertAlmostEqual(joint_optimum(costs*scale, latencies, accuracy, 3.5*scale, 4.5), .9125)
            self.assertAlmostEqual(joint_optimum(costs*scale, latencies, accuracy, 2.*scale, 8.), .7)

    def test_linked_budget_optima_match_analytic_convex_mixtures(self):
        rows = [
            {'configuration_id': 'a', 'accuracy': .5, 'gpu_usd_per_query': 1., 'request_latency_mean_seconds': 10.},
            {'configuration_id': 'b', 'accuracy': .9, 'gpu_usd_per_query': 3., 'request_latency_mean_seconds': 5.},
            {'configuration_id': 'c', 'accuracy': .95, 'gpu_usd_per_query': 5., 'request_latency_mean_seconds': 3.},
        ]
        points = linked_budget_path(rows, [.5, 1., 1.5, 2.],
            {'gpu_usd_per_query': 3., 'request_latency_mean_seconds': 10.})
        self.assertFalse(points[0]['feasible'])
        np.testing.assert_allclose([p['accuracy'] for p in points[1:]], [.9, .9375, .95], atol=2e-8)
        for point in points[1:]:
            weights = np.array([point['weights'].get(row['configuration_id'], 0.) for row in rows])
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertTrue((weights >= 0).all())
            for key, cap in [('gpu_usd_per_query', 'cost_cap'), ('request_latency_mean_seconds', 'latency_cap')]:
                measured_mix = sum(w * row[key] for w, row in zip(weights, rows))
                self.assertAlmostEqual(point[key], measured_mix)
                self.assertLessEqual(measured_mix, point[cap] + 1e-7)


if __name__ == '__main__':
    unittest.main()
