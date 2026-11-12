import unittest
from unittest.mock import patch
import numpy as np
from scripts.audit_tree_roundoff import tree_bounds, check_predictions
from scripts.advantage_head import predict
from scripts.joint_actions_v2 import ACTION_IDS


class TreeRoundoffAuditTests(unittest.TestCase):
    def tree(self):
        return dict(feature=0, threshold=.2, left={'value':[0.,1.,2.]},
                    right={'value':[3.,4.,5.]})

    def test_only_numeric_cutpoint_ties_allow_both_branches(self):
        lo, hi, count = tree_bounds(self.tree(), np.array([.2+1e-13]))
        np.testing.assert_array_equal(lo, [0,1,2]); np.testing.assert_array_equal(hi, [3,4,5])
        self.assertEqual(count, 1)

    def test_off_boundary_has_exact_leaf_without_output_tolerance(self):
        lo, hi, count = tree_bounds(self.tree(), np.array([.2+1e-7]))
        np.testing.assert_array_equal(lo, [3,4,5]); np.testing.assert_array_equal(hi, lo)
        self.assertEqual(count, 0)

    def test_nested_ambiguous_nodes_preserve_all_possible_leaf_bounds(self):
        tree = self.tree(); tree['left'] = dict(feature=1, threshold=.5,
            left={'value':[-2.,2.,4.]}, right={'value':[1.,6.,0.]})
        lo, hi, count = tree_bounds(tree, np.array([.2,.5]))
        np.testing.assert_array_equal(lo, [-2,2,0]); np.testing.assert_array_equal(hi, [3,6,5])
        self.assertEqual(count, 2)

    def test_prediction_forgery_is_rejected_away_from_cutpoint(self):
        priors = [{a: dict(probability=.5, action_tokens=100., submitted_tokens=200.,
            inference_calls=1 if a == 'STOP' else 2, tool_calls=int(a == 'VERIFY512'))
            for a in ACTION_IDS}]
        model = dict(schema='stop_relative_advantage_v1', kind='boost40', mean=[0.], scale=[1.],
            heads={a: dict(bias=[0.,0.,0.], learning_rate=.05, trees=[dict(feature=0, threshold=.2,
                left={'value':[0.,0.,0.]}, right={'value':[1.,0.,0.]})]) for a in ACTION_IDS})
        with patch('scripts.advantage_head.inputs', return_value=np.array([[.3]])), \
             patch('scripts.audit_tree_roundoff.inputs', return_value=np.array([[.3]])):
            saved = predict(model, [{}], priors)
            check_predictions(model, [{}], priors, np.zeros((1,2)), saved)
            saved[0]['CONTINUE512']['gain_over_stop'] = -.5
            with self.assertRaises(ValueError):
                check_predictions(model, [{}], priors, np.zeros((1,2)), saved)


if __name__ == '__main__': unittest.main()
