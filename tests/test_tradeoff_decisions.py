import unittest
import numpy as np

from scripts.plot_tradeoff_decisions import contrast


class TradeoffDecisionTests(unittest.TestCase):
    def test_saving_cost_and_losing_quality_have_distinct_signs(self):
        indices=np.asarray([[0,1],[1,0]])
        result=contrast([1,0],[50,50],[1,1],[100,100],indices)
        self.assertEqual(result['cost_saving_percent'],50)
        self.assertEqual(result['accuracy_change_pp'],-50)

    def test_cost_units_do_not_change_ratios_and_ratio_uses_mean_cost(self):
        indices=np.asarray([[0,1],[1,0]])
        a=contrast([1,1],[10,90],[1,1],[20,180],indices)
        b=contrast([1,1],[100,900],[1,1],[200,1800],indices)
        self.assertEqual(a,b)
        c=contrast([1,1],[0,100],[1,1],[10,100],indices)
        self.assertAlmostEqual(c['cost_saving_percent'],100*(1-100/110))


if __name__=='__main__':unittest.main()
