import json
from pathlib import Path
import unittest

from scripts.plot_loss_contours import loss,observed


class LossContourTests(unittest.TestCase):
    def test_indifference_units_and_preference_direction(self):
        self.assertAlmostEqual(float(loss(512,.70)),float(loss(1536,.80)))
        self.assertLess(float(loss(500,.80)),float(loss(600,.80)))
        self.assertLess(float(loss(500,.81)),float(loss(500,.80)))
        for tokens,accuracy,price in [(-1,.8,.1),(500,80,.1),(500,.8,-.1)]:
            with self.assertRaisesRegex(ValueError,'Invalid'):loss(tokens,accuracy,price)

    def test_actual_marker_losses_match_the_independent_audited_analysis(self):
        report=json.loads(Path('artifacts/budget-sweep-20261109/analysis/analysis.json').read_text())
        points=observed(report,'BudgetVoC');self.assertEqual(len(points),10)
        for p in points:
            self.assertAlmostEqual(float(loss(p['full_generated_tokens'],p['accuracy'])),p['total_loss'])
        with self.assertRaisesRegex(ValueError,'measured'):
            observed({**report,'synthetic_or_smoothed_points':True},'BudgetVoC')


if __name__=='__main__':unittest.main()
