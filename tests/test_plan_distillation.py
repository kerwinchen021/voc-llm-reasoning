import copy
import unittest
import numpy as np
from scripts.fit_plan_distillation import make_features, encode, fit_policy, infer, choose


class PlanDistillationTests(unittest.TestCase):
    def rows(self,n=32):
        return [dict(id=str(i),question=f'Compute the sum of {i+2} apples and {i+3} apples.',
                     prompt_ids=list(range(i+5)),prefix_text=f'We add {i+2} and {i+3}.',prefix_finish='length',
                     rollouts=[dict(final_text='hidden answer')],answer='private gold') for i in range(n)]

    def test_future_outputs_and_gold_cannot_change_features(self):
        rows=self.rows(96);h=np.random.default_rng(7).normal(size=(96,32));changed=copy.deepcopy(rows)
        for r in changed:r['rollouts']=[dict(final_text='completely different future')];r['answer']='different gold'
        for mode in ['numeric','hidden','text','rbf']:
            transform,z=make_features(rows,h,mode);z2=encode(transform,changed,h)
            if hasattr(z,'toarray'):z,z2=z.toarray(),z2.toarray()
            np.testing.assert_allclose(z,z2)

    def test_zero_price_tie_uses_complete_cost_and_terminal_always_stops(self):
        z=np.ones((12,2));c=np.ones((12,4,3));t=np.tile([600,250,400],(12,4,1))
        head=fit_policy(z,c,t,dict(C=1),0,.05)
        actual=infer(head,z,np.arange(12)==0)
        np.testing.assert_array_equal(actual,[0]+[1]*11)

    def test_infeasible_joint_target_falls_back_to_quality_control(self):
        rows=self.rows(24);h=np.zeros((24,32));c=np.tile([0.,0.,1.],(24,4,1));t=np.tile([100.,200.,300.],(24,4,1))
        p=dict(candidates=[dict(mode='numeric',C=.3)],prices=[0.,.15],weight_floor=.05,required_token_saving=.05)
        r=choose(rows,h,c,t,p,42,3)
        self.assertFalse(r['feasible']);self.assertEqual(r['selected'],r['quality']);self.assertEqual(r['selected']['accuracy'],1.)


if __name__=='__main__':unittest.main()
