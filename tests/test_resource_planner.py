import unittest

from scripts.run_resource_study import add_four_b,extension


class ResourcePlannerTests(unittest.TestCase):
    def test_runtime_only_rules_never_spend_beyond_remaining_or_partial_cohorts(self):
        walls={'0p6b':1000.,'1p7b':1500.}
        for remaining in (0,1000,4700,4800,10000):
            plan=extension(walls,remaining)
            self.assertIn(plan['total_questions'],(8,16,24))
            self.assertLessEqual(plan['estimated_additional_seconds'],remaining)
            self.assertEqual(plan['extension'],{8:None,16:'extension8',24:'extension16'}[plan['total_questions']])
        self.assertEqual(extension(walls,4699)['total_questions'],8)
        self.assertEqual(extension(walls,4700)['total_questions'],16)
        self.assertEqual(extension(walls,4800)['total_questions'],16)
        self.assertEqual(extension(walls,10000)['total_questions'],24)
        self.assertFalse(add_four_b(1500,5600)['run'])
        self.assertTrue(add_four_b(1500,5625)['run'])
        with self.assertRaises(ValueError):extension({'bad':float('nan')},10000)


if __name__=='__main__':unittest.main()
