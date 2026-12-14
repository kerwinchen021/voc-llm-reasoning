import unittest

from scripts.diagnose_tail_deployment import components


class PhysicalDecompositionTests(unittest.TestCase):
    def test_batch_cost_amortizes_shared_work_but_request_latency_does_not(self):
        batch = {'prefix_stage_wall_seconds': 4., 'feature_stage': {'wall_seconds': 2.},
            'controller_stage_wall_seconds': 1., 'wall_seconds': 16.,
            'queries': [{'latency_seconds': 12.} for _ in range(8)]}
        cost, latency = components([batch], 3.6)
        self.assertEqual(sum(cost.values()), 2.)
        self.assertEqual(cost['checkpoint'], .5)
        self.assertEqual(latency['checkpoint'], 4.)
        self.assertEqual(sum(latency.values()), 12.)
        self.assertEqual(latency['action_and_bookkeeping'], 5.)

    def test_negative_measured_residual_is_rejected(self):
        batch = {'prefix_stage_wall_seconds': 4., 'feature_stage': {'wall_seconds': 2.},
            'controller_stage_wall_seconds': 1., 'wall_seconds': 6.,
            'queries': [{'latency_seconds': 12.} for _ in range(8)]}
        with self.assertRaises((AssertionError, ValueError)):
            components([batch], 3.6)
