import random
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.analyze_joint_v2 import joint_optimum
from scripts.analyze_token004 import joint_envelope
from scripts.measure_token004 import formal_order
from scripts.token004_design import COHORT, NEW_PRIMARY, ORIGINAL, REFERENCE, gate
from voc_controller.pipeline import read_jsonl


class Token004Study(unittest.TestCase):
    def test_second_seed_keeps_original_eight_question_blocks(self):
        bank = {}
        for phase in ('test512','repeat128'):
            ids = [r['id'] for r in read_jsonl(COHORT/(phase+'.jsonl'))]
            loaded = [SimpleNamespace(id=pid) for pid in ids]
            random.Random(42).shuffle(loaded)
            bank[phase] = [q.id for q in formal_order(loaded, ids)]
        expected = [pid for i in range(0,64,4) for pid in bank['test512'][8*i:8*i+8]]
        self.assertEqual(expected,bank['repeat128'])
        self.assertEqual(len(set(expected)),128)
        with self.assertRaises(ValueError):
            formal_order([SimpleNamespace(id='a'),SimpleNamespace(id='b')],['a','a'])

    def test_gate_keeps_registered_primary_and_full_token_tolerance(self):
        def row(name,correct,tokens,wall,p95):
            return dict(name=name,correct=correct,questions=64,batches=8,tokens=tokens,batch_mean_s=wall,batch_p95_s=p95)
        base = [row(REFERENCE,49,850,30,49),row(ORIGINAL,49,851,31,51),row('TailVoC_0.055_batch_8',56,850,24,26)]
        self.assertTrue(gate(base+[row(NEW_PRIMARY,51,839,33,48)])['passed'])
        self.assertFalse(gate(base+[row(NEW_PRIMARY,50,839,33,48)])['passed'])
        self.assertFalse(gate(base+[row(NEW_PRIMARY,53,800,28,40)])['passed'])
        self.assertFalse(gate(base+[row(NEW_PRIMARY,51,853,32,52)])['passed'])

    def test_vectorized_joint_frontier_matches_independent_linear_programs(self):
        rng = np.random.default_rng(1241)
        for n in (1,2,3):
            t = rng.uniform(600,1000,(n,32)); w = rng.uniform(20,60,(n,32)); a = rng.uniform(.6,.86,(n,32))
            tcap = rng.uniform(630,960,32);wcap = rng.uniform(24,54,32)
            t[:,0] = 700;w[:,0] = 32;tcap[0] = 700;wcap[0] = 32
            values = joint_envelope(t,w,a,tcap,wcap)
            expected = [joint_optimum(t[:,i],w[:,i],a[:,i],tcap[i],wcap[i]) for i in range(32)]
            np.testing.assert_allclose(values,expected,atol=1e-8,equal_nan=True)

    def test_joint_interior_requires_three_mixed_policies(self):
        t=np.array([[1.],[1.],[4.]])
        w=np.array([[1.],[4.],[1.]])
        a=np.array([[.1],[.7],[.7]])
        np.testing.assert_allclose(joint_envelope(t,w,a,np.array([2.]),np.array([2.])),[.5])


if __name__=='__main__':
    unittest.main()
