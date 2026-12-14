import unittest
from unittest.mock import patch
import numpy as np
from scripts.transition_gain_head import ACTIONS,counts,predict
from scripts.joint_actions_v2 import ACTION_IDS


class TransitionGainTests(unittest.TestCase):
    def test_correction_minus_harm_equals_paired_marginal_gain(self):
        items=[dict(paired_outcomes={'STOP':s,'CONTINUE512':a})
            for s,a in [([0,1],[1,0]),([0,0],[1,0]),([1,1],[0,1]),([1,0],[1,1])]]
        wrong,fix=counts(items,'CONTINUE512',0);right,harm=counts(items,'CONTINUE512',1)
        np.testing.assert_array_equal(wrong+right,2)
        np.testing.assert_allclose((fix-harm)/2,
            [np.mean(r['paired_outcomes']['CONTINUE512'])-np.mean(r['paired_outcomes']['STOP']) for r in items])

    def test_zero_residual_recovers_prior_gain_and_preserves_costs(self):
        priors=[]
        for p0 in (.01,.5,.99):
            priors.append({a:dict(probability=p0 if a=='STOP' else .7,
                action_tokens=100.+j,submitted_tokens=200.+j,gain_over_stop=0.)
                for j,a in enumerate(ACTION_IDS)})
        model=dict(schema='paired_transition_gain_v1',feature_mode='causal',mean=[0.,0.],scale=[1.,1.],
            heads={a:{k:dict(coefficients=[0.,0.,0.]) for k in ('correction','harm')} for a in ACTIONS})
        with patch('scripts.transition_gain_head.inputs',return_value=np.zeros((3,2))):
            out=predict(model,[{}]*3,priors,priors,np.zeros((3,1024)))
        for old,new in zip(priors,out):
            for a in ACTIONS:
                self.assertAlmostEqual(new[a]['probability'],.7)
                self.assertAlmostEqual(new[a]['gain_over_stop'],.7-old['STOP']['probability'])
                self.assertEqual(new[a]['action_tokens'],old[a]['action_tokens'])
                self.assertEqual(new[a]['submitted_tokens'],old[a]['submitted_tokens'])
            self.assertEqual(new['STOP'],old['STOP'])

    def test_missing_joint_repeat_is_rejected(self):
        with self.assertRaises(ValueError):
            counts([dict(paired_outcomes={'STOP':[0,1],'CONTINUE512':[1]})],'CONTINUE512',0)


if __name__=='__main__':unittest.main()
