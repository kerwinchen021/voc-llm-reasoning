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


if __name__ == '__main__':
    unittest.main()
