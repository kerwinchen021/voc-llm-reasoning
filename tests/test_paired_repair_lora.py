import unittest
import numpy as np
import torch
from scripts.paired_repair_lora import decode,torch_values,loss,LONG_ACTIONS,predict_record,SCHEMA
from scripts.lora_value_controller import ValueHead
from scripts.lora_value_math import numeric
from voc_controller.state import State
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

    def test_long_action_decoder_matches_tensor_and_preserves_cost_slots(self):
        raw=torch.zeros((1,6,3),requires_grad=True)
        with torch.no_grad():raw[0,5,0]=1.2;raw[0,5,1]=-.7
        q,c=torch_values(raw,LONG_ACTIONS);r=decode(raw.detach().tolist()[0],LONG_ACTIONS)
        self.assertAlmostEqual(r['CONTINUE1536']['probability'],q[0,3].item(),places=6)
        self.assertEqual(c[0,3,0].item(),c[0,0,0].item())
        self.assertNotIn('unavailable_in_this_controller',r['CONTINUE1536'])
        y=torch.ones((1,4,3));y[:,:,0]=.5;counts=torch.tensor([[[2.,1.,2.,0.]]*3])
        value,_=loss(raw,y,torch.ones((1,4),dtype=torch.bool),torch.ones(1),counts);value.backward()
        self.assertTrue(bool(torch.isfinite(raw.grad).all()));self.assertGreater(raw.grad[0,5,:2].abs().sum().item(),0.)

    def test_portable_mlp_matches_actual_torch_head_on_causal_state(self):
        torch.manual_seed(29);head=ValueHead(16,18).eval()
        with torch.no_grad():head.linear2.weight.normal_(std=.04)
        state=State('q','2 plus3?',(1,),(2,3),'2+3=5','length',5632,42,0.,0.)
        h=torch.randn(16);n=np.clip(numeric(state),-6,6)
        with torch.inference_mode():raw=head(h[None],torch.tensor([n.tolist()],dtype=torch.float32))[0]
        v=lambda x:x.detach().tolist()
        saved=dict(norm_eps=head.norm.eps,norm_weight=v(head.norm.weight),norm_bias=v(head.norm.bias),
            linear1_weight=v(head.linear1.weight),linear1_bias=v(head.linear1.bias),linear2_weight=v(head.linear2.weight),linear2_bias=v(head.linear2.bias))
        record=dict(schema=SCHEMA,allowed_actions=list(LONG_ACTIONS),value_head=saved,numeric_mean=[0.]*18,numeric_scale=[1.]*18)
        portable=predict_record(record,[state],np.array([h.tolist()],np.float32))[0];native=decode(raw.tolist(),LONG_ACTIONS)
        for a in LONG_ACTIONS:
            self.assertAlmostEqual(portable[a]['probability'],native[a]['probability'],places=6)
            self.assertAlmostEqual(portable[a]['action_tokens'],native[a]['action_tokens'],delta=.01)


if __name__=='__main__':unittest.main()
