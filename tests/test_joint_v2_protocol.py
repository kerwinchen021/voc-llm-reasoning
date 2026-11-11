from dataclasses import replace
from types import SimpleNamespace
import unittest
from scripts.collect_joint_v2 import action_results
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.joint_v2_budget import prior_accounting,runtime_guard
from scripts.measure_joint_actions_v2 import configurations,action_spec
from scripts.run_joint_v2 import test_size
from scripts.audit_joint_v2 import ledger,checkpoint_pairing
from scripts.import_joint_v2_archive import accepted
from scripts.analyze_joint_v2 import groups,objective_groups
from voc_controller.state import State
from voc_baseline.inference import Generation


class Backend:
    fixture_only=True
    def prepare(self,text):return [99,100]
    def encode(self,text):return [101,102]
    def generate(self,prefix,budget,seed,*,reasoning):
        return Generation([201,202] if reasoning else [203],'2' if not reasoning else 'Check arithmetic.','length' if reasoning else 'eos',0.)
    def finalization_suffix(self,reason):return [204]


class JointProtocolTests(unittest.TestCase):
    def test_intervention_plan_is_distinct_from_core_mutated_prefix(self):
        state=State('q','question',(1,2),(3,)*256,'1 + 1 = 2','length',5632,42,0.,0.)
        problems=[SimpleNamespace(id='q',answer='2',grader='numeric_v2')]*6
        rows,_=action_results(Backend(),problems,[state]*6,list(ACTION_IDS),0)
        for a,(row,_,plan) in zip(ACTION_IDS,rows):
            self.assertTrue(row['correct'])
            if a!='STOP':self.assertEqual(row['intervention_prefix_token_ids'],plan['intervention_prefix_token_ids']+[201,202])
        self.assertEqual(rows[-1][2]['intervention_prefix_token_ids'],[99,100])
        self.assertIsNotNone(rows[-2][2]['verification'])
        for a,(row,_,plan) in zip(ACTION_IDS,rows):
            row['fixture_only']=False
            from scripts.joint_actions_v2 import SPECS
            action,budget=SPECS[a]
            q={'state':state.to_dict(),'action_record':row,'correct':row['correct'],
                'decision':{'action':action,'budget':budget,**plan}}
            ledger(q,deployment=False)
            changed={**q,'decision':{**q['decision'],'intervention_prefix_token_ids':[999]}}
            with self.assertRaises(ValueError):ledger(changed,deployment=False)

    def test_all24_configs_and_intermediate_fixed_budget_are_registered(self):
        cells=configurations();self.assertEqual(len(cells),24);self.assertEqual(len({c['name'] for c in cells}),24)
        self.assertEqual(len(configurations(True)),6)
        self.assertEqual(action_spec('CONTINUE768',768),('CONTINUE',768))
        self.assertEqual(sum(c['family']=='joint' for c in cells),8)
        self.assertTrue(any(c.get('action_id')=='VERIFY512' for c in cells))

    def test_cumulative55_guard_keeps_old_expenses_and_reserve(self):
        prior=prior_accounting();self.assertEqual(prior['current_planning_usd'],41.910252621349656)
        guard=runtime_guard(prior['current_planning_usd'],1.1)
        self.assertEqual(guard['provider_running_seconds_limit'],36000)
        self.assertLessEqual(guard['worst_project_planning_usd'],54.75)
        with self.assertRaises(ValueError):runtime_guard(1.,1.)
        with self.assertRaises(ValueError):runtime_guard(54.,1.)

    def test_test_size_depends_only_on_timing_and_remaining_allowance(self):
        self.assertEqual(test_size(100,3000)['questions'],96)
        self.assertEqual(test_size(100,2800)['questions'],96)
        self.assertEqual(test_size(100,2400)['questions'],64)
        self.assertEqual(test_size(100,2000)['questions'],0)
        with self.assertRaises(ValueError):test_size(0,10000)

    def test_holdout_outcomes_remain_opaque_before_choice_seal(self):
        self.assertTrue(accepted('test/a/states.jsonl','choices'))
        self.assertTrue(accepted('test/a/features.npy','choices'))
        self.assertFalse(accepted('test/a/batches.jsonl','choices'))
        self.assertFalse(accepted('test.log','choices'))
        self.assertTrue(accepted('timing8/a/batches.jsonl','choices'))
        self.assertFalse(accepted('test/a/states.jsonl','training'))

    def test_objective_comparison_counts_accuracy_and_token_ablations_as_controls(self):
        cells=configurations();points=[{'configuration_id':c['configuration_id']} for c in cells]
        family=groups(points);self.assertEqual(len(family['Joint VoC v2']),8);self.assertEqual(len(family['All baselines']),16)
        ours,baseline=objective_groups(points);self.assertEqual(len(ours),6);self.assertEqual(len(baseline),18)
        self.assertFalse(set(ours)&set(baseline));self.assertEqual(sorted(ours+baseline),list(range(24)))
        for i,c in enumerate(cells):
            if c.get('mode') in ('accuracy_only','token_only'):self.assertIn(i,baseline)

    def test_checkpoint_mismatches_and_discordant_outcomes_are_retained(self):
        s=State('q','question',(1,2),(3,)*256,'1 + 1 = 2','length',5632,42,0.,0.).to_dict()
        batches=[{'configuration_id':'baseline','queries':[{'problem_id':'q','state':s,'correct':False}]},
            {'configuration_id':'primary','queries':[{'problem_id':'q','state':{**s,'reasoning':(4,)*256},'correct':True}]}]
        r=checkpoint_pairing(batches,'primary','baseline');self.assertEqual(r['questions_dropped'],0)
        self.assertEqual(r['configurations']['primary']['mismatched_problem_ids'],['q'])
        self.assertEqual(r['primary_discordant_questions'],[{'problem_id':'q','candidate_correct':True,'baseline_correct':False,'checkpoint_identical':False}])


if __name__=='__main__':unittest.main()
