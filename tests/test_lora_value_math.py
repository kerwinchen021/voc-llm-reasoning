import copy
import unittest
import numpy as np
from scripts import lora_value_math as values
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE
from voc_controller.state import State


class LoraValueMathTests(unittest.TestCase):
    def test_missing_counterfactuals_are_masked_without_changing_observed_zero(self):
        rows = [{'observed': {'STOP': [0., .1, .4], REFERENCE: [.75, .5, 1.]}}]
        target, mask = values.targets(rows)
        self.assertTrue(mask[0, ACTION_IDS.index('STOP')])
        self.assertEqual(float(target[0, ACTION_IDS.index('STOP'), 0]), 0.)
        self.assertEqual(int(mask.sum()), 2)
        self.assertFalse(mask[0, ACTION_IDS.index('VERIFY512')])
        with self.assertRaises(ValueError):
            values.targets([{'observed': {'STOP': [1.1, .1, .4]}}])

    def test_reference_plus_delta_values_survive_serialization_and_clip_physical_budgets(self):
        import json
        raw = np.zeros((6, 3)); raw[values.REF] = [np.log(3), np.log(np.expm1(.5)), 0.]
        raw[ACTION_IDS.index('STOP'), 0] = -np.log(3)
        raw[ACTION_IDS.index('CONTINUE128'), 1] = 1e5
        decoded = values.decode(json.loads(json.dumps(raw.tolist())))
        self.assertAlmostEqual(decoded[REFERENCE]['probability'], .75)
        self.assertAlmostEqual(decoded['STOP']['probability'], .5)
        self.assertAlmostEqual(decoded[REFERENCE]['action_tokens'], 512.)
        self.assertEqual(decoded['CONTINUE128']['action_tokens'], 4096 + 128)
        self.assertEqual(decoded['STOP']['inference_calls'], 1)
        self.assertEqual(decoded['VERIFY512']['tool_calls'], 1)
        self.assertTrue(all(np.isfinite(v['action_tokens']) for v in decoded.values()))

    def test_numeric_inputs_do_not_use_ids_seeds_or_recorded_runtime(self):
        state = State('a', 'There are 12 boxes of 3 pens.', (1, 2), (3,) * 256,
                      '12 * 3 = 36.', 'length', 5632, 42, 0., 0.).to_dict()
        altered = copy.deepcopy(state)
        altered.update(problem_id='b', prefix_seed=999, prefix_s=999., prefix_wall_s=999.)
        first = values.numeric(State.from_dict(state))
        second = values.numeric(State.from_dict(altered))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (18,))


if __name__ == '__main__':
    unittest.main()
