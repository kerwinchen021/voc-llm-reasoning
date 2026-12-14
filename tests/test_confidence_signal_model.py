import json
import unittest

import numpy as np

from scripts import confidence_signal_model as model


class ConfidenceSignalTests(unittest.TestCase):
    def test_bad_alignment_and_extra_gold_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            model.design([{}], np.zeros((2, 8)))
        with self.assertRaisesRegex(ValueError, "only this training roster"):
            model.train([dict(id="a")], np.zeros((1, 1024)), {"a":"1", "heldout":"2"}, {}, np.zeros((1, 8)))

    def test_nested_fit_and_json_replay_preserve_choices(self):
        rng = np.random.default_rng(93)
        rows = []
        for i in range(18):
            repeats = [[dict(cap=cap, reason_ids=[3]*(cap-128), final_ids=[4]*5,
                             final_text=str(int(rng.integers(0,2)))) for cap in (128,256,384)] for _ in range(4)]
            rows.append(dict(id=f"synthetic:{i}", question=f"Add {i} and 2", prompt_ids=[1], prefix_ids=[2]*128,
                             prefix_text=f"We compute {i}+2.", prefix_finish="length", rollouts=repeats))
        rows[0]["prefix_finish"] = "think_end"
        hidden = rng.normal(size=(18, 1024)); extra = rng.normal(size=(18, 8))
        config = dict(outer_folds=3, inner_folds=2, cv_seed=41, fixed_price=.15,
                      candidates=[dict(mode="constant", alpha=0.)])
        result = model.train(rows, hidden, {r["id"]:"1" for r in rows}, config, extra)
        restored = json.loads(json.dumps(result, allow_nan=False))
        self.assertEqual(model.decisions(result, rows, hidden, extra), model.decisions(restored, rows, hidden, extra))
        self.assertFalse(result["training_gate_passed"])
        self.assertTrue(result["fresh_validation_required"])
        self.assertFalse(result["validation_used"])
        for policy in model.decisions(restored, rows, hidden, extra)["policies"].values():
            self.assertEqual(policy["choices"][0], 0)
        for fold in result["folds"]:
            self.assertFalse(set(fold["fit_ids"]) & set(fold["hold_ids"]))
