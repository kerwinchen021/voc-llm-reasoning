import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voc_controller.__main__ import main
from voc_controller.tradeoff import (analyze, break_even, mixture_accuracy,
                                    paired_comparison, pareto, randomized_frontier)


def point(name, cost, accuracy):
    return {'name': name, 'mean_full_generated_tokens': cost, 'accuracy': accuracy}


class TradeoffTests(unittest.TestCase):
    def test_frontier_must_beat_random_allocation_not_just_deterministic_points(self):
        points = [point('cheap', 100, .5), point('middle', 200, .6),
                  point('expensive', 300, .9), point('dominated', 400, .7)]
        self.assertEqual([p['name'] for p in pareto(points)], ['cheap', 'middle', 'expensive'])
        self.assertEqual([p['name'] for p in randomized_frontier(points)], ['cheap', 'expensive'])
        self.assertAlmostEqual(mixture_accuracy(points, 200), .7)
        self.assertIsNone(mixture_accuracy(points, 99))
        self.assertEqual(mixture_accuracy(points, 400), .9)
        self.assertEqual(len(randomized_frontier(points + [point('same', 100, .5)])), 2)

    def test_paired_bootstrap_uses_questions_and_flags_degenerate_samples(self):
        def rows(accuracy):
            return [{'question_key': str(i), 'accuracy': a,
                     'full_generated_tokens': 100, 'full_solver_s': 1.}
                    for i, a in enumerate(accuracy)]
        a, b = rows([.5, 1.]), rows([0., 1.])
        result = paired_comparison(a, b, samples=500)
        self.assertEqual(result['accuracy']['mean_difference'], .25)
        self.assertEqual(result['accuracy']['bootstrap_95']['low'], 0.)
        self.assertEqual(result['accuracy']['bootstrap_95']['high'], .5)
        identical = paired_comparison(a, a, samples=10)
        self.assertTrue(identical['accuracy']['bootstrap_95']['degenerate'])
        with self.assertRaises(ValueError):
            paired_comparison(a, b[:1])
        with self.assertRaises(ValueError):
            paired_comparison(a, a + a)

    def test_break_even_rejects_mixed_invalid_numbers_and_no_savings(self):
        self.assertEqual(break_even(1001, 20, 10), 101)
        self.assertIsNone(break_even(1000, 10, 10))
        self.assertIsNone(break_even(1000, 10, 20))
        for value in (-1, math.inf, math.nan, True):
            with self.assertRaises(ValueError):
                break_even(value, 20, 10)

    def test_real_pilot_full_cost_denominator_and_safe_cli_replay(self):
        collection = Path(__file__).resolve().parents[1]/'artifacts/long20-v2-20261109/collection'
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'report'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['tradeoff', '--input', str(collection), '--output', str(output),
                                       '--bootstrap-samples', '30', '--penalties', '0', '.8',
                                       '--fit-controllers', '--epochs', '1', '--ensemble', '2']), 0)
            report = json.loads((output/'report.json').read_text())
            points = {p['name']: p for p in report['fixed_policies']}
            self.assertFalse(report['independent_test'])
            self.assertEqual(points['STOP']['questions'], 20)
            self.assertEqual(points['STOP']['accuracy'], .75)
            self.assertEqual(points['STOP']['mean_full_generated_tokens'], 452.)
            self.assertEqual(points['CONTINUE_ELSE_STOP']['accuracy'], .85)
            self.assertEqual(points['CONTINUE_ELSE_STOP']['mean_full_generated_tokens'], 917.75)
            self.assertEqual(points['VERIFY_ELSE_STOP']['action_counts_questions'], {'STOP': 15, 'VERIFY': 5})
            self.assertEqual(report['offline_label_collection']['generated_tokens'], 74578)
            self.assertNotIn('RESTART_ELSE_STOP', report['pareto_names'])
            self.assertEqual(report['fixed_penalty_sweep'][0]['best_fixed_policy'], 'CONTINUE_ELSE_STOP')
            self.assertEqual(report['fixed_penalty_sweep'][-1]['best_fixed_policy'], 'STOP')
            self.assertEqual(len(report['learned_calibration_diagnostics']), 2)
            self.assertEqual(report['learned_calibration_diagnostics'][0]['policies'][0]['questions'], 7)
            # Re-running must never overwrite an archived analysis or controller.
            before = (output/'report.json').read_bytes()
            with self.assertRaises(ValueError):
                analyze(collection, output, bootstrap_samples=10)
            self.assertEqual(before, (output/'report.json').read_bytes())

    def test_multi_state_questions_and_nonfinite_penalties_rejected(self):
        item = {'state': {'question': 'same question'}}
        with patch('voc_controller.tradeoff.targets', return_value=([item, item], {})):
            with self.assertRaisesRegex(ValueError, 'one saved state'):
                analyze('unused', 'unused')
        for penalties in ([math.nan], [math.inf], [-1], [.1, .1]):
            with self.assertRaises(ValueError):
                analyze('unused', 'unused', penalties=penalties)


if __name__ == '__main__':
    unittest.main()
