import unittest

from scripts.audit_numeric_format import surface_grade
from voc_baseline.grading import grade_answer


class NumericSensitivityTests(unittest.TestCase):
    def test_currency_and_true_equality_without_changing_frozen_grader(self):
        for answer, gold in [(r'\boxed{\$70.00}', '70'), (r'\boxed{\$14,400}', '14400'),
                             (r'\boxed{130 + 220 = 350}', '350')]:
            self.assertTrue(surface_grade(answer, gold).correct)
            self.assertEqual(grade_answer(answer, gold, 'numeric').status, 'invalid_answer')
        self.assertFalse(surface_grade(r'\boxed{\$3}', '12').correct)

    def test_no_unit_stripping_false_equations_or_lucky_number_selection(self):
        for answer, gold in [(r'\boxed{2 \text{ days}}', '48'),
                             (r'\boxed{1 + 1 = 3}', '3'),
                             (r'\boxed{80 \text{ miles and } 150 \text{ miles}}', '150'),
                             (r'\boxed{7} then \boxed{\frac{2}{', '7'),
                             ('I tried 42 but did not finish.', '42')]:
            with self.subTest(answer=answer):
                self.assertFalse(surface_grade(answer, gold).correct)
                self.assertEqual(surface_grade(answer, gold).status, 'invalid_answer')


if __name__ == '__main__':
    unittest.main()
