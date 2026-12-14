import importlib.util
import unittest

from scripts.prepare_gain_study import prepare
from voc_baseline.grading import grade_answer
from voc_baseline.data import partition_for


class VersionedGradingTests(unittest.TestCase):
    def test_new_protocol_and_legacy_are_explicit(self):
        for answer, gold in [(r'\boxed{\$14,400}', '14400'),
                             (r'\boxed{130+220=350}', '350'), (r'\boxed{\frac{1}{2}}', '.5')]:
            self.assertTrue(grade_answer(answer, gold, 'numeric_v2').correct)
        self.assertEqual(grade_answer(r'\boxed{\$70}', '70', 'numeric').status, 'invalid_answer')
        self.assertFalse(grade_answer(r'\boxed{\$3}', '12', 'numeric_v2').correct)
        for answer in (r'\boxed{2 \text{ days}}', r'\boxed{1+1=3}',
                       r'\boxed{1/0=3}', r'\boxed{3} then \boxed{'):
            self.assertEqual(grade_answer(answer, '3', 'numeric_v2').status, 'invalid_answer')


class CohortTests(unittest.TestCase):
    def test_runtime_only_test_size_respects_time_and_count_ceiling(self):
        from scripts.run_gain_study import choose_test_size
        previous = 0
        for seconds in (5000, 10000, 20000, 28000):
            count, rate = choose_test_size(200, 100., seconds)
            self.assertLessEqual(count*(6500/rate+3)+1200, seconds)
            self.assertGreaterEqual(count, previous)
            previous = count
        self.assertEqual(choose_test_size(50, 100., 28000)[0], 50)
        with self.assertRaises(RuntimeError):
            choose_test_size(200, 10., 100)

    def test_membership_disjoint_and_selection_does_not_use_gold(self):
        rows = [{'question': f'Problem {i}: how many apples?', 'answer': f'Work #### {i}'} for i in range(200)]
        tests = [{'question': f'Test problem {i}: how many oranges?', 'answer': f'Work #### {i}'} for i in range(60)]
        forbidden = [rows[0]['question'], tests[0]['question']]
        train, test = prepare(rows, tests, forbidden, train_count=14, calibration_count=6, test_count=15)
        self.assertEqual(sum(partition_for(r['question']) == 'validation' for r in train), 6)
        self.assertFalse(set(forbidden) & {r['question'] for r in train+test})
        changed = [{**r, 'answer': 'Changed #### 99999'} for r in rows]
        other, _ = prepare(changed, tests, forbidden, train_count=14, calibration_count=6, test_count=15)
        self.assertEqual([r['id'] for r in train], [r['id'] for r in other])
        with self.assertRaises(ValueError):
            prepare(rows[:2], tests, forbidden)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'Optional controller dependency')
class GainModelTests(unittest.TestCase):
    def test_weighted_ridge_satisfies_primal_optimality(self):
        import numpy as np
        from voc_controller.gain_model import ridge
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(12, 5)), rng.normal(size=(12, 2))
        weight = np.linspace(.2, 1., 12)
        head = ridge(x, y, 2., weight)
        coef, bias = np.asarray(head['coef']).T, np.asarray(head['intercept'])
        residual = (x @ coef+bias-y)*weight[:, None]
        self.assertLess(np.max(np.abs(x.T @ residual+2.*coef)), 1e-10)
        self.assertLess(np.max(np.abs(residual.sum(axis=0))), 1e-10)

    def test_causal_features_pair_gain_and_cost_and_json_roundtrip(self):
        import json
        from voc_controller.gain_model import fit_heads, GainCostController
        from voc_controller.model import load_controller
        from voc_controller.state import State
        rows = []
        def state(index, resolved):
            marker = 'resolved exact solution' if resolved else 'uncertain need another approach'
            return State(str(index), f'{marker}: question {index}', tuple(range(3)),
                         tuple(range(16)), marker, 'length', 4608, 42, 0.)
        for i in range(40):
            resolved = i % 2 == 0
            rows.append({'state': state(i, resolved).to_dict(), 'partition': 'train',
                         'observed': {'STOP': [.95 if resolved else .35, .2, 4],
                                      'CONTINUE': [.95, .8, 4]}})
        rows.append({'state': state('calibrationonlyxyz', True).to_dict(), 'partition': 'validation',
                     'observed': {'STOP': [.95, .2, 4], 'CONTINUE': [.95, .8, 4]}})
        artifact = fit_heads(rows, 'text', .1)
        self.assertFalse(any('calibrationonlyxyz' in t for t in artifact['encoder']['vocabulary']))
        artifact.update(penalty=.1, fallback='CONTINUE')
        restored = load_controller(json.loads(json.dumps(artifact)))
        self.assertEqual(restored.choose(state(100, True), ['STOP', 'CONTINUE'])[0], 'STOP')
        self.assertEqual(restored.choose(state(101, False), ['STOP', 'CONTINUE'])[0], 'CONTINUE')
        expensive = GainCostController({**artifact, 'penalty': 5.})
        self.assertEqual(expensive.choose(state(101, False), ['STOP', 'CONTINUE'])[0], 'STOP')
        broken = json.loads(json.dumps(artifact)); broken['heads']['STOP']['coef'][0] = []
        with self.assertRaises(ValueError):
            GainCostController(broken)


if __name__ == '__main__':
    unittest.main()
