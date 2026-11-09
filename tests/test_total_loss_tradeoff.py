import unittest

from scripts.plot_total_loss_tradeoff import scalarized_points


class TotalLossTests(unittest.TestCase):
    def test_all_modes_use_the_same_evaluation_price(self):
        report={'by_price':{'0.8':{'accuracy':.8,'full_generated_tokens':512},
                            '0':{'accuracy':.9,'full_generated_tokens':1024}}}
        fixed=[{'name':'CONTINUE','accuracy':.75,'mean_full_generated_tokens':256}]
        rows=scalarized_points(report,fixed,.1);by_name={r['name']:r for r in rows}
        self.assertAlmostEqual(by_name['Crossfit λ=0.8']['total_loss'],.25)
        self.assertAlmostEqual(by_name['Crossfit λ=0']['total_loss'],.2)
        self.assertAlmostEqual(by_name['CONTINUE']['total_loss'],.275)
        self.assertEqual([r['generated_tokens'] for r in rows],[256,512,1024])
        self.assertTrue(all(r['evaluation_weight']==.1 for r in rows))

    def test_invalid_values_fail_instead_of_moving_points(self):
        report={'by_price':{'0.1':{'accuracy':.8,'full_generated_tokens':512}}}
        for weight in (-.1,float('nan')):
            with self.assertRaises(ValueError):scalarized_points(report,[],weight)
        for accuracy,cost in ((1.1,100),(.8,-1),(.8,float('nan'))):
            with self.assertRaises(ValueError):
                scalarized_points({'by_price':{'0.1':{'accuracy':accuracy,'full_generated_tokens':cost}}},[],.1)


if __name__=='__main__':unittest.main()
