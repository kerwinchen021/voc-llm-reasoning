import copy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.joint_actions_v2 import ACTION_IDS
from scripts.reweighted_advantage_head import fit, predict
from scripts.semantic_advantage_head import fit as original_fit, predict as original_predict


class GainSensitivityTests(unittest.TestCase):
    def bank(self):
        rng = np.random.default_rng(29); h = rng.normal(size=(48, 40))
        priors = [{a: dict(probability=.7, action_tokens=300.+j, submitted_tokens=500.,
            inference_calls=1 if j == 0 else 2, tool_calls=int(j == 4))
            for j, a in enumerate(ACTION_IDS)} for _ in h]
        items = [dict(state={}, observed={a: [.4 if j == 0 else .4+.2*(s > 0), .3, .5]
            for j, a in enumerate(ACTION_IDS)}) for s in h[:, 0]]
        return h, priors, items

    def test_reference_gain_matches_original_and_serving_costs_stay_frozen(self):
        h, priors, items = self.bank()
        with patch('scripts.reweighted_advantage_head.inputs', return_value=np.zeros((48, 42))), \
             patch('scripts.semantic_advantage_head.inputs', return_value=np.zeros((48, 42))):
            old = original_fit(items, priors, 'full_ridge1000', h, old_count=8)
            values = original_predict(old, [{}]*48, priors, h)
            new = fit(items, priors, h, old_count=8, coherent=False)
            actual = predict(new, [{}]*48, priors, values, h)
        for a, b in zip(actual, values):
            for action in ACTION_IDS:
                self.assertAlmostEqual(a[action]['gain_over_stop'], b[action]['gain_over_stop'], places=11)
                self.assertAlmostEqual(a[action]['probability'], b[action]['probability'], places=11)
                for field in ('action_tokens', 'submitted_tokens', 'inference_calls', 'tool_calls'):
                    self.assertEqual(a[action][field], b[action][field])

    def test_zero_weight_old_labels_do_not_affect_fitted_predictions(self):
        h, priors, items = self.bank(); changed = copy.deepcopy(items)
        for item in changed[:8]:
            for value in item['observed'].values(): value[0] = 1.-value[0]
        with patch('scripts.reweighted_advantage_head.inputs', return_value=np.zeros((48, 42))):
            a = fit(items, priors, h, old_count=8, old_weight=0)
            b = fit(changed, priors, h, old_count=8, old_weight=0)
        self.assertEqual(a, b)

    def test_coherent_gains_equal_marginal_probability_differences(self):
        h, priors, items = self.bank()
        with patch('scripts.reweighted_advantage_head.inputs', return_value=np.zeros((48, 42))):
            model = fit(items, priors, h, old_count=8)
            for action in ACTION_IDS:
                model['heads'][action]['coefficients'][0] = 5. if action != 'STOP' else 0.
            values = predict(model, [{}]*48, priors, priors, h)
        for row in values:
            for action in ACTION_IDS:
                self.assertAlmostEqual(row[action]['gain_over_stop'], row[action]['probability']-row['STOP']['probability'])

    def test_single_query_does_not_depend_on_other_query_features(self):
        h, priors, items = self.bank()
        with patch('scripts.reweighted_advantage_head.inputs', return_value=np.zeros((48, 42))):
            model = fit(items, priors, h, old_count=8)
            together = predict(model, [{}]*48, priors, priors, h)
        with patch('scripts.reweighted_advantage_head.inputs', return_value=np.zeros((1, 42))):
            alone = predict(model, [{}], priors[:1], priors[:1], h[:1])
        for action in ACTION_IDS:
            self.assertAlmostEqual(alone[0][action]['gain_over_stop'], together[0][action]['gain_over_stop'])


if __name__ == '__main__': unittest.main()
