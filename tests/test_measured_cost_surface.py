import unittest
import numpy as np
from scripts.measured_cost_surface import vertices,interpolate,diagnostic


class SurfaceTests(unittest.TestCase):
    def test_linear_surface_is_exact_and_never_extrapolates(self):
        v=np.array([[100,.5,1.],[300,.5,3.],[100,.9,5.],[300,.9,7.]])
        values,_=interpolate(v,np.array([[200,.7],[20,.7],[200,.95]]))
        self.assertAlmostEqual(values[0],4.,places=12)
        self.assertTrue(np.isnan(values[1:]).all())

    def test_coincident_costs_do_not_create_extra_coordinates(self):
        rows=[dict(full_generated_tokens=t,accuracy=a,gpu_usd_per_query=c/1000)
            for t,a,c in [(100,.5,1.),(300,.5,3.),(100,.9,5.),(100,.5,2.)]]
        self.assertEqual(len(vertices(rows)),3)
        self.assertEqual(vertices(rows)[0,2],1.)
        d=diagnostic(rows);self.assertEqual(d['actual_configurations'],4)
        self.assertEqual(d['duplicated_coordinates'],1);self.assertFalse(d['observations_added'])

    def test_no_surface_is_claimed_for_collinear_data(self):
        v=np.array([[100,.5,1.],[200,.6,2.],[300,.7,3.]])
        with self.assertRaises(ValueError):interpolate(v,np.array([[200,.6]]))


if __name__=='__main__':unittest.main()
