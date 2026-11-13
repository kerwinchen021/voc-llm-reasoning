import unittest
import numpy as np
import torch
from scripts.paired_repair_lora import decode,torch_values,loss
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.dense_stop_design import ACTIONS


class RepairRepresentationTests(unittest.TestCase):
    def test_portable_decode_matches_tensor_probabilities_and_costs(self):
        torch.manual_seed(9);raw=torch.randn(7,6,3);q,cost=torch_values(raw)
        qs=q.detach().tolist();cs=cost.detach().tolist()
        for i,r in enumerate(raw.detach().tolist()):
            decoded=decode(r)
            for j,a in enumerate(ACTIONS):
                self.assertAlmostEqual(decoded[a]['probability'],qs[i][j],places=6)
                budget=0 if a=='STOP' else int(a.removeprefix('CONTINUE'))
                expected=np.clip(np.expm1(np.clip(cs[i][j][0],0,4))*1024,1,4096+budget)
                self.assertAlmostEqual(decoded[a]['action_tokens'],expected,delta=1e-3)

    def test_factorization_remains_coherent_at_extreme_logits(self):
        rng=np.random.default_rng(21)
        for r in rng.normal(0,40,size=(100,6,3)):
            row=decode(r);p0=row['STOP']['probability']
            self.assertEqual(row['STOP']['gain_over_stop'],0.)
            for a in ACTIONS:
                self.assertTrue(0<=row[a]['probability']<=1)
                self.assertAlmostEqual(row[a]['probability']-p0,row[a]['gain_over_stop'])
            self.assertTrue(all(row[a]['unavailable_in_this_controller'] for a in ACTION_IDS if a not in ACTIONS))

    def test_aggregate_only_rows_contribute_no_invented_conditional_loss(self):
        raw=torch.zeros((2,6,3),requires_grad=True);target=torch.ones((2,3,3));target[:,:,0]=.5
        mask=torch.ones((2,3),dtype=torch.bool);weight=torch.tensor([.25,1.]);counts=torch.zeros((2,2,4))
        value,parts=loss(raw,target,mask,weight,counts)
        self.assertEqual(parts['conditional'],0.);value.backward();self.assertTrue(bool(torch.isfinite(raw.grad).all()))

    def test_actual_conditional_counts_have_finite_gradients(self):
        raw=torch.zeros((2,6,3),requires_grad=True);target=torch.ones((2,3,3));target[:,:,0]=.5
        counts=torch.tensor([[[0.,0.,0.,0.]]*2,[[3.,2.,5.,1.],[3.,3.,5.,0.]]])
        value,parts=loss(raw,target,torch.ones((2,3),dtype=torch.bool),torch.tensor([.25,1.]),counts)
        self.assertGreater(parts['conditional'],0.);value.backward()
        self.assertTrue(bool(torch.isfinite(raw.grad).all()));self.assertTrue(bool(raw.grad[1,:5,0].abs().sum()>0))


if __name__=='__main__':unittest.main()
