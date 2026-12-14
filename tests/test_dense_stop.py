import copy
from itertools import product
import unittest
from unittest.mock import patch
import numpy as np
from scripts.dense_stop_design import ACTIONS,PRICES,configurations,guard,evaluation_size
from scripts.dense_stop_policy import plan,corrected,mean_values
from scripts.collect_dense_stop import contexts
from scripts.calibrate_dense_stop import records
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.batch_tail_cost import TAIL_FIELDS
from voc_controller.state import State


def state(i=0):
    return State(f'q{i}','12 pens.',(1,2),(3,4),'12 + 1 = 13.','length',5632,42,0.,0.)


def values(gains=None):
    gains=gains or [0.,.04,.09,.5,.6,.8]
    return {a:dict(probability=.6 if j==0 else .6+min(gains[j],.4),gain_over_stop=gains[j],
        action_tokens=200.+j*150,submitted_tokens=500.,inference_calls=1 if j==0 else 2,
        tool_calls=int(a=='VERIFY512')) for j,a in enumerate(ACTION_IDS)}


def cost():
    coef=[1.]+[0.]*18
    return dict(point=dict(schema='batch_tail_cost_v1',feature_family='tail',feature_fields=list(TAIL_FIELDS),
        heads=dict(action_wall_seconds=coef,action_mean_latency_seconds=coef)),
        token_tail={a:dict(ratio=1.,additive=0.) for a in ACTION_IDS},residual_margin_seconds=[0.,0.])


class DenseStopTests(unittest.TestCase):
    def test_carried_80_cap_and_independent_deadlines(self):
        prior=69.59186373246075
        for hourly in (1.,1.1):
            for failed in (0.,.9):
                g=guard(prior,hourly,failed)
                self.assertLessEqual(g['worst_cumulative_planning_usd'],80.)
                self.assertEqual(g['project_total_limit_usd'],80.)
                self.assertAlmostEqual(g['new_stage_allowance_usd'],80-prior)
                self.assertLessEqual(g['guest_seconds_limit'],g['provider_seconds_limit']-600)
                self.assertFalse(g['allowance_reset'])
        for args in [(0.,1.1,0.),(prior,float('nan'),0.),(prior,1.2,0.),(prior,1.1,-1.),(prior,1.1,1.)]:
            with self.assertRaises(ValueError):guard(*args)

    def test_real_configurations_and_controls_are_not_grid_interpolation(self):
        cells=configurations();self.assertEqual(len(cells),35)
        self.assertEqual(len({r['configuration_id'] for r in cells}),35)
        self.assertEqual(sum(r['family']=='dense_stop' for r in cells),20)
        self.assertEqual(sum(r['family']=='fixed' for r in cells),9)
        self.assertEqual(sum(r['family']=='accuracy_control' for r in cells),1)
        self.assertEqual(sum(r['family']=='mean_control' for r in cells),1)
        self.assertTrue(any(r['family']=='previous' for r in cells))
        self.assertTrue(all(r['batch_size']==8 for r in cells))

    def test_four_repeats_share_the_three_action_menu(self):
        rows=contexts(2);self.assertEqual(len(rows),14)
        uniform=[(a,r) for k,a,r in rows if k=='uniform']
        self.assertEqual(set(uniform),set(product(ACTIONS,range(4))))
        self.assertEqual(len(uniform),12)

    def test_exact_plan_ignores_larger_unavailable_action_gains(self):
        for objective in ('tokens','joint'):
            aa,_,m=plan([values()],[state()],cost(),0.,objective)
            self.assertEqual(aa,['CONTINUE512']);self.assertTrue(m['search_exact'])
            self.assertEqual(m['candidate_plans'],3)
        aa,_,_=plan([values([0.,-.1,-.2,.9,.9,.9])],[state()],cost(),0.)
        self.assertEqual(aa,['STOP'])

    def test_separable_decision_matches_exhaustive_utility(self):
        vs=[values(),values([0.,.11,.08,.9,.9,.9]),values([0.,-.04,.03,.9,.9,.9])]
        ss=[state(i) for i in range(3)];price=.12
        aa,_,_=plan(vs,ss,cost(),price)
        anchor=2+np.mean([v['CONTINUE512']['action_tokens'] for v in vs])
        def utility(combo):return np.mean([v[a]['gain_over_stop']-price*v[a]['action_tokens']/anchor for v,a in zip(vs,combo)])
        self.assertAlmostEqual(utility(aa),max(utility(c) for c in product(ACTIONS,repeat=3)),places=12)

    def test_eight_requests_enumerate_every_restricted_combination(self):
        aa,_,m=plan([values() for _ in range(8)],[state(i) for i in range(8)],cost(),0.,'joint')
        self.assertEqual(m['candidate_plans'],3**8);self.assertEqual(aa,['CONTINUE512']*8)
        self.assertFalse(m['hard_caps_enforced']);self.assertFalse(m['fallback'])

    def test_resource_calibration_never_uses_correctness(self):
        b=dict(block_index=0,wall_seconds=6.,queries=[dict(decision=dict(action_id='STOP',
            predicted_resources=dict(batch_seconds=4.,mean_latency_seconds=3.)),latency_seconds=5.,correct=False)])
        other=copy.deepcopy(b);other['queries'][0]['correct']=True
        for x,y in zip(records([b]),records([other])):np.testing.assert_array_equal(x,y)
        rs=corrected(np.array([[2.,1.]]),np.array([[0,1]]),dict(coefficients=[[0.,10.],[0.,0.]]))
        self.assertLessEqual(rs[0,1],rs[0,0])

    def test_runtime_size_depends_on_training_timing_only(self):
        self.assertEqual(evaluation_size(100.,3000),64)
        self.assertEqual(evaluation_size(100.,1200),32)
        self.assertEqual(evaluation_size(100.,700),0)
        for args in [(0.,1000),(float('nan'),1000),(100,-1)]:
            with self.assertRaises(ValueError):evaluation_size(*args)

    def test_mean_control_is_coherent_and_keeps_cost_forecasts(self):
        before=values();after=mean_values([before],{'CONTINUE128':.9,'CONTINUE512':-.9})[0]
        self.assertAlmostEqual(after['CONTINUE128']['probability'],1.)
        self.assertAlmostEqual(after['CONTINUE512']['probability'],0.)
        self.assertEqual(after['CONTINUE512']['action_tokens'],before['CONTINUE512']['action_tokens'])
        self.assertEqual(after['STOP']['gain_over_stop'],0.)

    def test_confidence_control_uses_the_new_matched_head(self):
        from scripts.measure_dense_stop import select
        old=values();new=values();old['STOP']['probability']=.1;new['STOP']['probability']=.99
        with patch('scripts.measure_dense_stop.prior_values',return_value=[old]),patch('scripts.measure_dense_stop.gain_predict',return_value=[new]):
            aa,_,_,_,_=select(dict(family='confidence',threshold=.8),[state()],np.zeros((1,1024)),{'head':{}},0.,0.)
        self.assertEqual(aa,['STOP'])

    def test_invalid_forecast_or_overhead_is_rejected(self):
        with self.assertRaises(ValueError):plan([values()],[state()],cost(),float('nan'))
        with self.assertRaises(ValueError):plan([values()],[state()],cost(),.1,prefix_seconds=-1)
        v=values();v['STOP']['gain_over_stop']=.01
        with self.assertRaises(ValueError):plan([v],[state()],cost(),.1)

    def test_paired_validation_rejects_missing_repeats_and_changed_prefix(self):
        from scripts.train_dense_stop import validate_paired
        s=state();item=dict(state=s.to_dict(),observed={'STOP':[.5,100/1024,200/1024]})
        batches=[dict(kind='uniform',target_action_id='STOP',repeat=r,queries=[dict(state=s.to_dict(),
            decision={'action_id':'STOP'},correct=bool(r%2),action_record=dict(correct=bool(r%2),
            cost=dict(generated_tokens=100,input_tokens_submitted=200)))]) for r in range(4)]
        validate_paired([item],batches)
        with self.assertRaises(ValueError):validate_paired([item],batches[:2])
        bad=copy.deepcopy(batches);bad[0]['queries'][0]['state']['reasoning']=[99]
        with self.assertRaises(ValueError):validate_paired([item],bad)
        bad=copy.deepcopy(batches);bad[0]['queries'][0]['action_record']['cost']['generated_tokens']=500
        with self.assertRaises(ValueError):validate_paired([item],bad)


if __name__=='__main__':unittest.main()
