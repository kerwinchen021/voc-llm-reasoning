import unittest
import numpy as np

from scripts.paired_flip_stopping import design, mixture, predict, stop, upper_hull


class PairedFlipTests(unittest.TestCase):
    def test_rescue_and_spoil_are_distinct_and_a_negative_threshold_allows_uncertain_steps(self):
        head=dict(center=[0],scale=[1],coef=[[0],[0],[0],[0]],intercept=np.log([.12,.17,.21,.50]),classes=[0,1,2,3])
        probabilities=predict(head,[[0]])[0]
        delta=probabilities[1]-probabilities[2]
        score=dict(flip=[delta,.01])
        self.assertTrue(stop("flip/256/0",128,"length",score))
        self.assertFalse(stop("flip/256/-0.05",128,"length",score))
        self.assertFalse(stop("flip/384/0",128,"length",score))
        self.assertTrue(stop("flip/384/-1.5",256,"think_end",None))
        self.assertTrue(stop("flip/128/-1.5",128,"length",None))

    def test_cell_encoding_distinguishes_interventions(self):
        a=design(np.ones(6),128,256)
        self.assertFalse(np.array_equal(a,design(np.ones(6),128,384)))
        self.assertFalse(np.array_equal(a,design(np.ones(6),256,384)))

    def test_validation_recipes_have_fixed_weights_and_report_outside_support(self):
        hull=upper_hull([(100,.6,"a"),(150,.63,"x"),(200,.7,"b"),(200,.7,"z"),(220,.65,"d")])
        self.assertEqual([p[2] for p in hull],["a","b"])
        self.assertEqual(mixture(hull,"tokens",150),[["a",.5],["b",.5]])
        self.assertAlmostEqual(mixture(hull,"accuracy",.65)[1][1],.5)
        self.assertIsNone(mixture(hull,"tokens",80))
        self.assertIsNone(mixture(hull,"accuracy",.71))
