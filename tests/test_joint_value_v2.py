import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np

from scripts.joint_value_v2 import choose, plans, resource_features, rich_features
from voc_controller.state import State


class JointValueV2Tests(unittest.TestCase):
    def states(self):
        return [State(str(i),'Question',(1,2),(3,)*256,'2 + 2 = 4','length',5632,42,0.,0.) for i in range(2)]

    def model(self):
        return {'gpu_usd_per_hour':.7,'resource_heads':{
            'action_wall_seconds':[0,0,1,0,0,0],
            'action_mean_latency_seconds':[0,1,0,0,0,0]}}

    def prediction(self, _model, state, _embedding):
        p=(.8,.8,.8,.85) if state['problem_id']=='0' else (.7,.75,.9,.9)
        return {b:{'probability':v,'action_tokens':100+b} for b,v in zip((0,128,512,1536),p)}

    def test_quality_protection_does_not_sell_known_accuracy_for_savings(self):
        states=self.states()
        with patch('scripts.joint_value_v2.predict',side_effect=self.prediction):
            budgets,_,_,meta=choose(self.model(),states,np.zeros((2,2)),controller_reserve_seconds=0)
        self.assertEqual(budgets,[0,512])
        self.assertGreaterEqual(meta['risk_adjusted_predicted_accuracy'],meta['reference_predicted_accuracy'])
        self.assertTrue(meta['predicted_constraints_feasible'])

    def test_paid_features_cannot_disappear_on_fallback(self):
        states=self.states()
        def tied(*args):return {b:{'probability':.8,'action_tokens':100+b} for b in (0,128,512,1536)}
        with patch('scripts.joint_value_v2.predict',side_effect=tied):
            budgets,_,resource,meta=choose(self.model(),states,np.zeros((2,2)),feature_seconds=10.)
        self.assertEqual(budgets,[512,512]);self.assertTrue(meta['fallback'])
        self.assertTrue(meta['fallback_may_exceed_requested_caps'])
        self.assertGreater(resource['batch_seconds'],10.)

    def test_risk_penalty_can_reject_unsupported_quality_gain(self):
        states=[self.states()[0]];model=self.model();model['gain_error_radius']={'0':.5,'128':.5,'1536':.5}
        def uncertain(*args):return {b:{'probability':(.81 if b==0 else .8),'action_tokens':100+b} for b in (0,128,512,1536)}
        with patch('scripts.joint_value_v2.predict',side_effect=uncertain):
            budgets,_,_,meta=choose(model,states,np.zeros((1,2)),quality_risk=.1,controller_reserve_seconds=0)
        self.assertEqual(budgets,[512]);self.assertFalse(meta['fallback'])

    def test_both_resource_constraints_restrict_the_same_quality_safe_plan(self):
        model=self.model();model['resource_heads']={
            'action_wall_seconds':[0,1,0,0,0,0],
            'action_mean_latency_seconds':[0,0,0,2,0,0]}
        def values(_model,state,_embedding):
            row=self.prediction(_model,state,_embedding)
            if state['problem_id']=='0':row[0]['probability']=.82
            return row
        with patch('scripts.joint_value_v2.predict',side_effect=values):
            strict,_,_,_=choose(model,self.states(),np.zeros((2,2)),controller_reserve_seconds=0)
            loose,_,_,_=choose(model,self.states(),np.zeros((2,2)),latency_ratio=1000.,controller_reserve_seconds=0)
        self.assertEqual(strict,[512,512]);self.assertEqual(loose,[0,512])

    def test_vectorized_resources_equal_scalar_features_for_every_small_plan(self):
        states=self.states();values=[self.prediction(None,s.to_dict(),None) for s in states]
        bs,_,x=plans(states,values)
        for budgets,vector in zip(bs,x):np.testing.assert_allclose(vector,resource_features(states,values,budgets))

    def test_completed_or_exhausted_reasoning_cannot_continue(self):
        states=[replace(self.states()[0],finish_reason='think_end'),replace(self.states()[1],remaining=4096)]
        with patch('scripts.joint_value_v2.predict',side_effect=self.prediction):
            budgets,_,_,meta=choose(self.model(),states,np.zeros((2,2)),controller_reserve_seconds=0)
        self.assertEqual(budgets,[0,0]);self.assertEqual(meta['candidate_plans'],1)

    def test_arithmetic_features_read_claims_and_do_not_need_gold(self):
        state=self.states()[0]
        self.assertEqual(rich_features(state)[:3].tolist(),[1.,1.,0.])
        self.assertEqual(rich_features(replace(state,text='2 + 2 = 5'))[:3].tolist(),[1.,0.,1.])
        self.assertEqual(rich_features(replace(state,text='We need to calculate'))[:3].tolist(),[0.,0.,0.])


if __name__=='__main__':unittest.main()
