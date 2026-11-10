import unittest

import numpy as np

from scripts.empirical_budget_envelope import envelope,solve


class EmpiricalEnvelopeTests(unittest.TestCase):
    def points(self):
        # Synthetic unit-test strategies only. No figures or experiment data.
        return [{'configuration_id':str(i),'full_generated_tokens':t,'accuracy':a,
                 'gpu_usd_per_query':c,'request_latency_mean_seconds':l}
                for i,(t,a,c,l) in enumerate([(100,.6,.2,2),(200,.9,.5,5),(400,.7,.2,3)])]

    def test_peak_is_on_the_budget_curve_without_a_preference_function(self):
        data=self.points();report=envelope(data,.5,10,[100,200,400])
        self.assertFalse(report['preference_loss_defined'])
        self.assertAlmostEqual(report['peak']['accuracy'],.9,7)
        self.assertAlmostEqual(report['peak']['full_generated_tokens'],200.,5)
        self.assertAlmostEqual(report['curve'][1]['optimum']['accuracy'],report['peak']['accuracy'])
        self.assertGreater(report['curve'][1]['optimum']['accuracy'],report['curve'][2]['optimum']['accuracy'])

    def test_dollar_and_mean_latency_caps_are_both_enforced(self):
        data=self.points();best=solve(data,.3,10)
        self.assertLessEqual(best['gpu_usd_per_query'],.30000001)
        self.assertAlmostEqual(best['accuracy'],.7+(.9-.7)/3,7)
        tight=solve(data,.5,3)
        self.assertLessEqual(tight['request_latency_mean_seconds'],3.0000001)
        self.assertAlmostEqual(tight['accuracy'],.7,7)
        self.assertIsNone(solve(data,.1,10))
        self.assertIsNone(solve(data,.5,10,50))

    def test_curve_is_concave_where_feasible_without_fitting_a_u(self):
        data=self.points();ys=[solve(data,.5,10,t)['accuracy'] for t in np.linspace(100,400,16)]
        self.assertTrue((np.diff(ys,2)<=1e-7).all())
        self.assertAlmostEqual(sum(solve(data,.3,10)['weights'].values()),1.)


if __name__=='__main__':unittest.main()
