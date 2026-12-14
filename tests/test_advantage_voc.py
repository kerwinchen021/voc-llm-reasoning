import json
import unittest
from unittest.mock import patch
import numpy as np
from scripts.advantage_head import fit, predict, fit_tree, tree_predict, budget_accuracy
from scripts.advantage_policy import plan
from scripts.advantage_design import guard, evaluation_size, configurations
from scripts.collect_advantage import collection_size, contexts
from scripts.joint_actions_v2 import ACTION_IDS
from voc_controller.state import State


def prior():
    return {a:dict(probability=.75, action_tokens=200.+100*j,
        submitted_tokens=500., inference_calls=1 if j==0 else 2, tool_calls=int(a=='VERIFY512'))
        for j,a in enumerate(ACTION_IDS)}


class AdvantageTests(unittest.TestCase):
    def test_new_cloud_script_is_recognized_by_detached_transport(self):
        from scripts.gcloud_detached_adapter import is_detached_study
        self.assertTrue(is_detached_study('sudo VOC_DEADLINE_EPOCH=123 bash /opt/task/scripts/gcp_advantage_vm.sh'))
        self.assertFalse(is_detached_study('cat /opt/task/outputs/advantage-voc/current_phase.json'))

    def test_training_frontier_matches_analytic_two_policy_solution(self):
        self.assertAlmostEqual(budget_accuracy([100,300],[.5,.9],200),.7)
        self.assertTrue(np.isnan(budget_accuracy([100,300],[.5,.9],50)))
        self.assertAlmostEqual(budget_accuracy([100,100],[.5,.9],100),.9)

    def test_accuracy_only_and_previous_risk_stay_in_strong_control_envelope(self):
        from scripts.analyze_joint_v2 import groups, objective_groups
        from scripts.analyze_advantage_voc import analysis_configurations
        cells=analysis_configurations();points=[{'configuration_id':c['configuration_id']} for c in cells]
        suite=groups(points,analysis_configurations);ours,bases=objective_groups(points,analysis_configurations)
        self.assertEqual(len(suite['Advantage VoC']),8)
        self.assertEqual(len(suite['All baselines']),14)
        self.assertEqual(len(ours),8);self.assertEqual(len(bases),14)
        self.assertTrue(all(i in bases for i,c in enumerate(cells) if c['family'] in ('advantage_accuracy','risk_previous','confidence','matched_confidence')))

    def test_matched_confidence_uses_the_new_shared_head(self):
        from scripts.measure_advantage_voc import select
        state=State('q','12 pens.',(1,2),(3,4),'12 + 1 = 13.','length',5632,42,0.,0.)
        old=prior();new=prior();old['STOP']['probability']=.2;new['STOP']['probability']=.99
        with patch('scripts.measure_advantage_voc.prior_values',return_value=[old]),patch('scripts.measure_advantage_voc.gain_predict',return_value=[new]):
            frozen=select(dict(family='confidence',threshold=.8),[state],np.zeros((1,1024)),{},0.,0.)
            matched=select(dict(family='matched_confidence',threshold=.8),[state],np.zeros((1,1024)),{'head':{}},0.,0.)
        self.assertEqual(frozen[0],['CONTINUE512']);self.assertEqual(matched[0],['STOP'])
        self.assertEqual(matched[2],[new])

    def test_portable_tree_retains_repair_and_harm_after_serialization(self):
        x=np.linspace(-1,1,120)[:,None]
        y=np.c_[np.where(x[:,0]<0,-.2,.2),np.zeros((120,2))]
        tree=fit_tree(x,y,np.ones(120),depth=2)
        restored=json.loads(json.dumps(tree));pred=tree_predict(restored,x)
        self.assertLess(pred[:30,0].mean(),-.1)
        self.assertGreater(pred[-30:,0].mean(),.1)

    def test_gain_rank_survives_marginal_probability_clipping(self):
        values=prior()
        gains=(0., .1, .2, -.1, .9, .15)
        for a,g in zip(ACTION_IDS,gains):
            values[a].update(probability=1., gain_over_stop=g)
        # Constant one-second physical cost isolates quality in this analytic
        # example. VERIFY has the largest gain but is outside the trained menu.
        coeff=[1.]+[0.]*18
        cost=dict(point=dict(schema='batch_tail_cost_v1',feature_family='tail',
            feature_fields=__import__('scripts.batch_tail_cost',fromlist=['TAIL_FIELDS']).TAIL_FIELDS,
            heads=dict(action_wall_seconds=coeff,action_mean_latency_seconds=coeff)),
            token_tail={a:dict(ratio=1.,additive=0.) for a in ACTION_IDS},residual_margin_seconds=[0.,0.])
        cost['point']['feature_fields']=list(cost['point']['feature_fields'])
        state=State('q','12 pens.',(1,2),(3,4),'12 + 1 = 13.','length',5632,42,0.,0.)
        aa,_,meta=plan([values],[state],cost,price=0.)
        self.assertEqual(aa,['CONTINUE512']);self.assertTrue(meta['search_exact'])
        self.assertFalse(meta['hard_caps_enforced'])

    def test_repair_and_harm_are_learned_and_missing_labels_not_imputed(self):
        x=np.linspace(-1,1,80)[:,None];items=[];values=[prior() for _ in x]
        for v in x[:,0]:
            observed={a:[.6 if j==0 else .6+.2*v, .3, .5] for j,a in enumerate(ACTION_IDS)}
            items.append(dict(state={},observed=observed))
        for r in items[:20]:del r['observed']['VERIFY512']
        with patch('scripts.advantage_head.inputs',return_value=x):
            model=fit(items,values,'ridge10',old_count=8)
            result=predict(json.loads(json.dumps(model)),[{}]*80,values)
        self.assertEqual(model['heads']['VERIFY512']['observed_labels'],60)
        self.assertTrue(all(r['STOP']['gain_over_stop']==0 for r in result))
        self.assertLess(result[0]['CONTINUE512']['gain_over_stop'],0)
        self.assertGreater(result[-1]['CONTINUE512']['gain_over_stop'],0)
        self.assertTrue(all(1<=r['STOP']['action_tokens']<=4096 for r in result))

    def test_cumulative_guard_carries_previous_allocation_and_reserve(self):
        prior_cost=61.1316970657941;g=guard(prior_cost,1.1)
        self.assertLessEqual(g['worst_cumulative_planning_usd'],70.)
        self.assertEqual(g['new_stage_allowance_usd'],70-prior_cost)
        self.assertLessEqual(g['guest_seconds_limit'],g['provider_seconds_limit']-600)
        self.assertFalse(g['allowance_reset'])
        for prior_value,rate,failed in [(0.,1.1,0.),(prior_cost,.1,0.),(prior_cost,1.1,1.)]:
            with self.assertRaises(ValueError):guard(prior_value,rate,failed)

    def test_runtime_sizes_only_use_timing_and_keep_strong_controls(self):
        self.assertEqual(evaluation_size(400.,13000),192)
        self.assertEqual(evaluation_size(400.,8500),128)
        self.assertEqual(evaluation_size(400.,1000),0)
        self.assertEqual(collection_size(300.,22000),256)
        cells=configurations();self.assertEqual(len(cells),22)
        self.assertEqual(sum(c['family']=='confidence' for c in cells),3)
        self.assertEqual(sum(c['family']=='matched_confidence' for c in cells),3)
        rows=contexts(0);self.assertEqual(len(rows),12)
        self.assertEqual(sum(kind=='uniform' for kind,_,_ in rows),10)


if __name__=='__main__':unittest.main()
