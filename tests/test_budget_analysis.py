import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analyze_budget_trial import mixture_accuracy,replay
from scripts.audit_budget_trial import audit_collection_budget

TRAIN=Path('artifacts/budget-sweep-20261109/run/training20')


class BudgetAnalysisTests(unittest.TestCase):
    def test_mixture_uses_nonadjacent_rules_and_preserves_infeasibility(self):
        cost=np.array([[100,200,300,400],[100,200,300,400]],float)
        acc=np.array([[.5,.5,.55,.9],[.5,.5,.55,.9]])
        result=mixture_accuracy(cost,acc,np.array([250,99]))
        self.assertAlmostEqual(result[0],.7)
        self.assertTrue(np.isnan(result[1]))
        self.assertAlmostEqual(float(mixture_accuracy(cost[0],acc[0],np.array(500.))),.9)
        # Coincident cost rules retain the more accurate rule and do not divide by zero.
        self.assertAlmostEqual(float(mixture_accuracy([100,100,200,300],[.4,.7,.6,.8],np.array(100.))),.7)

    def test_replay_charges_prefix_once_averages_repeats_and_retains_controller(self):
        item={'state_id':'s','state':{'question':'Question','problem_id':'gsm8k:test:0',
            'reasoning':[1]*256,'prompt':[2]*10,'prefix_wall_s':3.},
            'policies':{'Fixed_512':{'budget':512,'controller_s':.2}}}
        rows=[{'state_id':'s','budget':512,'repeat':r,'correct':bool(r),
               'cost':{'generated_tokens':t,'solver_s':s,'input_tokens_submitted':i}}
              for r,t,s,i in [(0,100,2.,20),(1,300,4.,40)]]
        keys,names,data,records=replay([item,{**copy.deepcopy(item),'state_id':'s2',
            'state':{**item['state'],'question':'Second question'}}],rows+
            [{**r,'state_id':'s2'} for r in rows])
        np.testing.assert_allclose(data[0,0],[.5,456,6.2,40,.2])
        self.assertEqual(len(records),2)
        with self.assertRaisesRegex(ValueError,'two paired repeats'):
            replay([item,{**item,'state':{**item['state'],'question':'Other'}}],rows[:1])

    def test_audit_rejects_seed_prefix_budget_missing_pair_and_cost_tampering(self):
        manifest=json.loads((TRAIN/'manifest.json').read_text())
        item=json.loads((TRAIN/'states.jsonl').read_text().splitlines()[0])
        rows=[json.loads(l) for l in (TRAIN/'rollouts.jsonl').read_text().splitlines()
              if json.loads(l)['state_id']==item['state_id']]
        manifest['dataset']['ids']=[item['state']['problem_id']]
        manifest['counts']=dict(states=1,rollouts=8,checkpoint_errors=0,rollout_errors=0)
        def check(changed,pattern=None):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                (root/'manifest.json').write_text(json.dumps(manifest))
                (root/'states.jsonl').write_text(json.dumps(item)+'\n')
                (root/'rollouts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in changed))
                (root/'errors.jsonl').write_text('')
                if pattern:
                    with self.assertRaisesRegex(ValueError,pattern):audit_collection_budget(root,'budget_train')
                else:self.assertEqual(audit_collection_budget(root,'budget_train')[3]['rollouts'],8)
        check(rows)
        altered=copy.deepcopy(rows);altered[0]['seed']+=1;check(altered,'seed')
        altered=copy.deepcopy(rows);altered[1]['intervention_prefix_token_ids'][0]+=1;check(altered,'prefix')
        altered=copy.deepcopy(rows);altered[1]['budget']=64;check(altered,'unexpected')
        altered=copy.deepcopy(rows);altered[0]['cost']['generated_tokens']+=1;check(altered,'ledger')
        check(rows[:-1],'Missing paired')


class BudgetOracleTests(unittest.TestCase):
    def test_ranking_checks_action_contrasts_within_the_same_prefix(self):
        from scripts.diagnose_budget_values import ranking_question
        paired={b:[{'correct':y,'cost':{'generated_tokens':100}}] for b,y in [(0,1),(128,0),(512,0)]}
        pred={str(b):{'delta_correctness':p,'delta_tokens':0.} for b,p in [(0,0.),(128,.1),(512,.2)]}
        report=ranking_question(paired,pred)
        self.assertEqual(report['informative_pairs'],2)
        self.assertEqual(report['agreement'],0.)
        self.assertIsNone(ranking_question({0:paired[0]},pred)['agreement'])

    def test_oracle_never_selects_using_the_scored_repeat(self):
        from scripts.diagnose_budget_values import oracle_question
        rows=lambda values:[{'repeat':r,'correct':bool(v),'cost':{'generated_tokens':100}}
                            for r,v in enumerate(values)]
        report=oracle_question({0:rows([1,0]),128:rows([0,1])},256)
        cost=.1*356/1024
        self.assertAlmostEqual(report['optimistic_same_sample_mean_utility'],.5-cost)
        self.assertAlmostEqual(report['leave_one_repeat_out_utility'],-cost)
        self.assertEqual(report['leave_one_repeat_out_budgets'],[128,0])
        with self.assertRaisesRegex(ValueError,'two complete'):
            oracle_question({0:rows([1])},256)


if __name__=='__main__':unittest.main()
