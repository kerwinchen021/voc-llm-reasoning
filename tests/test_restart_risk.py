import unittest
import numpy as np
from scripts.restart_risk_design import guard,configurations,PREVIOUS
from scripts.restart_risk_policy import plan,fit_token_tail,calibrate
from scripts.batch_tail_cost import TAIL_FIELDS,TARGETS
from scripts.joint_actions_v2 import ACTION_IDS
from voc_controller.state import State
import json

class RestartRiskTests(unittest.TestCase):
    def setUp(self):
        self.state=State('test','How many apples?',(1,2),(3,),'1 + 2 = 3.','length',5632,42,0.,0.)
        self.values={a:dict(probability=.7,action_tokens=600.,submitted_tokens=100.,inference_calls=2,tool_calls=int(a=='VERIFY512')) for a in ACTION_IDS}
        heads={name:[.1,0.,10.]+[0.]*(len(TAIL_FIELDS)-3) for name in TARGETS}
        self.model=dict(point=dict(schema='batch_tail_cost_v1',feature_family='tail',feature_fields=list(TAIL_FIELDS),heads=heads),token_tail={a:dict(ratio=1.,additive=0.) for a in ACTION_IDS},residual_margin_seconds=[0.,0.])
    def test_reference_is_an_explicit_choice_with_paid_overhead(self):
        self.values['CONTINUE512']['probability']=.9
        aa,rr,meta=plan([self.values],[self.state],self.model,price=0.,prefix_seconds=5.,feature_seconds=2.)
        self.assertEqual(aa,['CONTINUE512']);self.assertTrue(meta['reference_selected']);self.assertFalse(meta['fallback'])
        self.assertGreater(rr['batch_seconds'],7.);self.assertFalse(meta['hard_caps_enforced'])
    def test_tail_penalty_can_prevent_a_misleading_restart(self):
        self.values['RESTART512'].update(probability=.91,action_tokens=500.)
        self.values['CONTINUE512']['probability']=.9
        self.model['token_tail']['RESTART512']['ratio']=5.
        aa,_,_=plan([self.values],[self.state],self.model,price=.1,tail_weight=.35)
        self.assertNotEqual(aa,['RESTART512'])
        aa,_,_=plan([self.values],[self.state],self.model,price=.1,tail_weight=0.)
        self.assertEqual(aa,['RESTART512'])
    def test_tail_calibration_uses_full_rollouts_and_stays_nonnegative(self):
        rows=[dict(action=a,predicted=100.,actual=100.+i*100) for a in ACTION_IDS for i in range(10)]
        t=fit_token_tail(rows);self.assertEqual(t['RESTART512']['ratio'],10.);self.assertEqual(t['STOP']['additive'],900.)
        v=calibrate([self.values],dict(logit_bias={a:0. for a in ACTION_IDS}))[0]
        self.assertAlmostEqual(v['STOP']['probability'],.7)
    def test_no_new_allowance_can_reset_the_closed_chain(self):
        prior=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
        g=guard(prior,1.1);self.assertLessEqual(g['worst_cumulative_planning_usd']-prior,4.)
        self.assertEqual(g['guest_seconds_limit'],g['provider_seconds_limit']-600)
        with self.assertRaises((ValueError,AssertionError)):guard(prior-1,1.1)
    def test_accuracy_only_and_no_tail_controls_remain_in_grid(self):
        rows=configurations();self.assertEqual(len(rows),16)
        self.assertEqual(sum(r['family']=='risk' for r in rows),6)
        self.assertEqual(sum(r['family']=='risk_accuracy' for r in rows),1)
        self.assertEqual(sum(r['family']=='risk_ablation' for r in rows),1)
        from scripts.analyze_restart_risk import analysis_configurations
        from scripts.analyze_joint_v2 import groups,objective_groups
        points=[{'configuration_id':r['configuration_id']} for r in rows]
        g=groups(points,analysis_configurations);a,b=objective_groups(points,analysis_configurations)
        self.assertEqual((len(g['Risk-aware VoC']),len(g['All baselines'])),(6,10))
        self.assertEqual((len(a),len(b)),(6,10))
    def test_fresh_outcomes_remain_opaque_until_pushed_seal(self):
        from scripts.import_restart_risk import accepted
        for name in ('test64.log','test64/RiskVoC_NoTailSelected_batch_8/batches.jsonl'):
            self.assertFalse(accepted(name,'choices'));self.assertTrue(accepted(name,'full'))
        self.assertTrue(accepted('model/PRIMARY_LOCK.json','choices'))

if __name__=='__main__':unittest.main()
