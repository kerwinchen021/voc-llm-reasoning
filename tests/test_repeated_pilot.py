import copy
import unittest

import numpy as np

from scripts.repeated_pilot_design import CAPS, sample_seed
from scripts.repeated_pilot_model import targets, fit_head, predict, policy_values, choose
from scripts.run_repeated_pilot import collect_actions, prefix_hash
from voc_baseline.inference import Generation


class FakeBackend:
    def __init__(self):
        self.requests=[]

    def generate_many(self,requests):
        self.requests.extend(requests)
        return [Generation([100+seed%97]*(cap if reasoning else 3),"answer", "length" if reasoning else "eos", .01)
                for _,cap,seed,reasoning in requests]

    def finalization_suffix(self,generation):
        return [999]


class RepeatedPilotTests(unittest.TestCase):
    def test_no_rng_collision_between_actions_stages_or_repeats(self):
        seeds=[sample_seed("q1",r,c,s) for r in range(4) for c in CAPS for s in ("reason","final")]
        self.assertEqual(len(seeds),len(set(seeds)))

    def test_all_actions_fork_exactly_same_prefix_and_count_full_tokens(self):
        backend=FakeBackend()
        row=dict(id="q1",prompt_ids=[8,9],prefix_ids=[3]*128,prefix_text="prefix",prefix_finish="length",rollouts=[])
        original=prefix_hash(row)
        rows=collect_actions(backend,[row],4,float("inf"),[])
        self.assertEqual(prefix_hash(row),original)
        self.assertEqual(len(rows[0]["rollouts"]),4)
        for repeat in rows[0]["rollouts"]:
            for a in repeat:
                self.assertEqual(a["full_generated_tokens"],a["cap"]+3)
        for request in backend.requests:
            self.assertEqual(request[0][:130],[8,9]+[3]*128)
            if request[3]:
                self.assertEqual(len(request[0]),130)
            else:
                self.assertEqual(request[1],4096)

    def test_natural_finish_aliases_stop_and_never_continues(self):
        backend=FakeBackend()
        row=dict(id="q1",prompt_ids=[8],prefix_ids=[3],prefix_text="prefix",prefix_finish="think_end",rollouts=[])
        collect_actions(backend,[row],4,float("inf"),[])
        self.assertEqual(len(backend.requests),4)
        self.assertTrue(all(not r[3] for r in backend.requests))
        self.assertTrue(all(a["aliased_stop"] for r in row["rollouts"] for a in r[1:]))

    def test_joint_targets_preserve_mean_correctness_contrast(self):
        correct=np.array([[[0,1,0],[1,0,1],[0,0,1],[1,1,1]]])
        target=targets(correct,np.ones_like(correct)*200)
        joint=target[:,1:9].reshape(1,2,4)
        np.testing.assert_allclose(joint[:,:,1]-joint[:,:,2],correct.mean(1)[:,1:]-correct.mean(1)[:,0,None])

    def test_exported_fit_is_finite_on_extreme_unseen_features(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(24,4));hidden=rng.normal(size=(24,20))
        correct=rng.integers(0,2,size=(24,4,3));cost=rng.uniform(128,600,size=(24,4,3))
        head=fit_head(x,hidden,targets(correct,cost),"semantic",10)
        before=copy.deepcopy(head)
        prediction=predict(head,x*1e8,hidden*1e8)
        self.assertEqual(head,before)
        self.assertTrue(all(np.isfinite(p).all() for p in prediction.values()))
        self.assertTrue((prediction["tokens"]>=1).all())

    def test_policy_values_keep_repeats_within_question(self):
        correct=np.array([[[0,1,0],[1,1,0]],[[1,0,1],[1,0,0]]])
        values=policy_values(correct,correct+200,{"p":[1,2]})["p"]
        np.testing.assert_allclose(values,[[1,201],[.5,200.5]])

    def test_deadline_prevents_generation(self):
        backend=FakeBackend();row=dict(id="q",prefix_finish="length",rollouts=[])
        with self.assertRaisesRegex(ValueError,"deadline"):
            collect_actions(backend,[row],4,0,[])
        self.assertFalse(backend.requests)


if __name__=="__main__":
    unittest.main()
