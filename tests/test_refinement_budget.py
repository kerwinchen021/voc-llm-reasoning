import unittest
from scripts.run_gain_refinement import pilot_size,TIME_PER_QUESTION


class RefinementBudgetTests(unittest.TestCase):
    def test_only_complete_predeclared_pilot_sizes_fit(self):
        self.assertIsNone(pilot_size(30*TIME_PER_QUESTION*1.25+299))
        self.assertEqual(pilot_size(30*TIME_PER_QUESTION*1.25+300),30)
        self.assertEqual(pilot_size(50*TIME_PER_QUESTION*1.25+300),50)


if __name__=='__main__':unittest.main()
