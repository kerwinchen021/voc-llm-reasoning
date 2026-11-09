import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional plotting dependencies not installed')
class BudgetMatchedPlotTests(unittest.TestCase):
    def test_vectorized_mixture_matches_independent_scalar_frontier(self):
        import numpy as np
        from scripts.plot_comparison import fixed_mixture_envelope
        from voc_controller.tradeoff import mixture_accuracy
        points = [{'name': name, 'mean_full_generated_tokens': cost, 'accuracy': accuracy}
                  for name, cost, accuracy in [('cheap', 100, .5), ('middle', 200, .6),
                                                ('expensive', 300, .9), ('dominated', 400, .7)]]
        budgets = np.asarray([50., 100., 150., 200., 300., 350., 500.])
        costs = np.asarray([[p['mean_full_generated_tokens']]*len(budgets) for p in points])
        accuracy = np.asarray([[p['accuracy']]*len(budgets) for p in points])
        actual = fixed_mixture_envelope(costs, accuracy, budgets)
        for budget, value in zip(budgets, actual):
            expected = mixture_accuracy(points, budget)
            if expected is None:
                self.assertTrue(math.isnan(value))
            else:
                self.assertAlmostEqual(value, expected)
        duplicate = fixed_mixture_envelope(np.asarray([[100., 100.], [100., 100.]]),
                                           np.asarray([[.5, .5], [.5, .5]]), np.asarray([99., 100.]))
        self.assertTrue(math.isnan(duplicate[0]))
        self.assertEqual(duplicate[1], .5)


if __name__ == '__main__':
    unittest.main()
