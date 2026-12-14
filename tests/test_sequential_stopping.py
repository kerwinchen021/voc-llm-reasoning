import unittest

import numpy as np

from scripts.measure_sequential_stopping import collect_batch
from scripts.sequential_stopping import LEVELS, policy_grid, policy_id, should_stop
from voc_baseline.inference import Generation


class SequentialStoppingTests(unittest.TestCase):
    def test_predicted_incremental_cost_can_reverse_a_fixed_cost_decision(self):
        # A 128-token stretch may shorten the eventual final answer by more than 128 tokens.
        estimates = np.array([[.75, 450], [.74, 200], [.99, 900]])
        self.assertTrue(should_stop(("constant_cost",256,.1),128,"length",estimates))
        self.assertFalse(should_stop(("predicted_cost",256,.1),128,"length",estimates))
        self.assertTrue(should_stop(("gain_only",256,0.),128,"length",estimates))
        self.assertTrue(should_stop(("predicted_cost",128,.1),128,"length",None))

    def test_matched_frontiers_interpolate_only_inside_feasible_support(self):
        from scripts.analyze_sequential_stopping import matched_metrics
        grid=[("fixed",128,0.),("fixed",256,0.),("predicted_cost",128,.04),("predicted_cost",256,.04)]
        first=np.array([[0,100,128],[1,300,256],[0,100,128],[1,200,256]])
        values=np.stack([first, first])
        reg={"baseline_families":["fixed"], "matched_accuracy_targets":[.5],
             "matched_token_targets":[90,150], "reference_caps":[]}
        rows=matched_metrics(values,grid,reg,np.array([[.5,.5],[1.,0.]]))
        at_accuracy,unsupported,at_tokens=rows
        self.assertAlmostEqual(at_accuracy["value"],25.)
        self.assertEqual((at_accuracy["discrete_voc"],at_accuracy["discrete_baseline"]),(200.,300.))
        self.assertAlmostEqual(at_tokens["value"],25.)
        self.assertIsNone(unsupported["value"])
        self.assertEqual(unsupported["jointly_feasible_fraction"],0.)

    def test_live_choices_are_sealed_before_answer_and_a_natural_end_is_shared(self):
        events = []

        class Backend:
            tokenizer = None

            def __init__(self):
                self.tokenizer = self

            def decode(self, ids, **kwargs):
                return "reasoning " * len(ids)

            def prepare(self, question):
                return [7]

            def generate_many(self, requests):
                prefix, _, _, reasoning = requests[0]
                events.append("reason" if reasoning else "answer")
                if not reasoning:
                    return [Generation([4, 5], "42", "eos", 0.)]
                if len(prefix) == 1:
                    return [Generation([3]*128, "thought", "length", 0.)]
                return [Generation([9], "end", "think_end", 0.)]

            def finalization_suffix(self, chunk):
                return [6] if chunk.finish_reason == "think_end" else [8]

        size = 2 * len(LEVELS)
        head = {"heads":{"128":{"center":[0]*11, "scale":[1]*11, "coef":np.zeros((11,size)).tolist(),
                                "intercept":[.5,.2]*len(LEVELS)}}}
        seals = []
        def seal(row):
            events.append("seal")
            seals.append(row)

        traces = collect_batch(Backend(), [{"id":"q","question":"How many?"}], head, seal)
        self.assertEqual(events, ["reason","seal","answer","reason","seal","answer"])
        self.assertEqual([len(n["reason_ids"]) for n in traces[0]["nodes"]],[128,129])
        chosen = [p for r in seals for p in r["stopped"]]
        self.assertCountEqual(chosen, [policy_id(p) for p in policy_grid()])
        self.assertIn("fixed/768/0", seals[-1]["stopped"])
