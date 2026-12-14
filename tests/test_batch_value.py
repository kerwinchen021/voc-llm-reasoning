import unittest
from unittest.mock import patch
import numpy as np

from scripts.batch_value import choose_batch,cost_features
from voc_controller.state import State


class BatchValueTests(unittest.TestCase):
    def test_resource_targets_charge_only_features_used_at_deployment(self):
        from scripts.batch_value import resource_targets
        batch={'equivalent_full_batch_seconds':12.,'equivalent_full_mean_latency_seconds':10.,
               'feature_stage':{'wall_seconds':2.}}
        self.assertEqual(resource_targets(batch,'semantic'),[12.,10.])
        self.assertEqual(resource_targets(batch,'counts'),[10.,8.])
        batch['feature_stage']['wall_seconds']=20.
        with self.assertRaises(ValueError):resource_targets(batch,'counts')

    def states(self):
        return [State(str(i),'Question',(1,2),(3,)*256,'reasoning','length',5632,42,0.,0.) for i in range(2)]
    def values(self,state):
        good=state['problem_id']=='0'
        return {b:{'probability':(.6 if b==0 else .7) if good else .95,
                   'action_tokens':20+b} for b in (0,128,512,1536)}
    def model(self):
        return {'gpu_usd_per_hour':.2129,'resource_heads':{
            'batch_seconds':[0,0,0,0,0,1000,0,0],
            'mean_latency_seconds':[1,0,0,0,0,0,100,0]}}
    def test_joint_decision_can_avoid_expensive_mixed_budget_context(self):
        states=self.states();embeddings=np.zeros((2,2))
        with patch('scripts.batch_value.predict',side_effect=lambda model,state,e:self.values(state)):
            token,_,_=choose_batch(self.model(),states,embeddings,0,token_only=True)
            joint,_,_=choose_batch(self.model(),states,embeddings,.1)
        self.assertEqual(token,[128,0]);self.assertEqual(joint,[128,128])
    def test_latency_price_changes_actions_and_zero_price_is_accuracy_only(self):
        states=self.states();embeddings=np.zeros((2,2));model=self.model()
        with patch('scripts.batch_value.predict',side_effect=lambda model,state,e:self.values(state)):
            accuracy,_,_=choose_batch(model,states,embeddings,0,0)
            fast,_,_=choose_batch(model,states,embeddings,0,1.)
        self.assertEqual(accuracy,[128,0]);self.assertEqual(fast,[0,0])
    def test_completed_reasoning_cannot_receive_more_thinking(self):
        from dataclasses import replace
        states=[replace(s,finish_reason='think_end') for s in self.states()]
        with patch('scripts.batch_value.predict',side_effect=lambda model,state,e:self.values(state)):
            result,values,_=choose_batch(self.model(),states,np.zeros((2,2)),0,0)
        self.assertEqual(result,[0,0]);self.assertEqual(len(cost_features(states,values,result)),8)

    def test_sub_ulp_gain_does_not_change_reproducible_budget_tie(self):
        def nearly_tied(model,state,e):
            return {b:{'probability':.7+(1e-14 if b else 0.),'action_tokens':20+b} for b in (0,128,512,1536)}
        with patch('scripts.batch_value.predict',side_effect=nearly_tied):
            budgets,_,_=choose_batch(self.model(),self.states(),np.zeros((2,2)),0,0)
        self.assertEqual(budgets,[0,0])


if __name__=='__main__':unittest.main()
