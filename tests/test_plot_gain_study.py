import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional plotting dependencies')
class GainTradeoffPlotTests(unittest.TestCase):
    def test_same_quality_lp_matches_independent_frontier_inversion(self):
        import numpy as np
        from scripts.plot_gain_study import minimum_cost_at_quality
        from voc_controller.tradeoff import mixture_accuracy
        points = [{'name': name, 'mean_full_generated_tokens': cost, 'accuracy': acc}
                  for name,cost,acc in [('a',100,.5),('b',200,.6),('c',300,.9),('d',400,.7),('e',100,.4)]]
        targets = np.asarray([.3,.5,.55,.6,.75,.9,.95])
        costs = np.asarray([[p['mean_full_generated_tokens']]*len(targets) for p in points])
        accuracies = np.asarray([[p['accuracy']]*len(targets) for p in points])
        for i,target in enumerate(targets):
            actual = minimum_cost_at_quality(costs[:,i:i+1],accuracies[:,i:i+1],target)[0]
            if target > .9:
                self.assertTrue(math.isnan(actual)); continue
            low,high = 100.,400.
            for _ in range(60):
                mid=(low+high)/2
                if mixture_accuracy(points,mid) >= target: high=mid
                else: low=mid
            self.assertAlmostEqual(actual,high,places=9)
        # Same-quality policies and bootstrap draws have different feasible sets.
        value=minimum_cost_at_quality([[1,1,1],[2,2,2]],[[.8,.6,.8],[.8,.6,.9]],.8)
        self.assertEqual(value[0],1)
        self.assertTrue(math.isnan(value[1]))
        self.assertEqual(value[2],1)

    def test_replay_overhead_sorted_paired_bootstrap_and_infeasible_targets(self):
        from scripts.plot_gain_study import analyze, PRIMARY
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            names=[PRIMARY,'LegacyNewData_lambda_0.1','Confidence_lambda_0.1','SelfAssess_lambda_0.1']
            states=[];rollouts=[]
            for i,question in enumerate(('z last','a first','m middle')):
                state={'question':question,'problem_id':str(i),'reasoning':[1,2],
                       'prompt':[3],'prefix_wall_s':1.}
                policies={name:{'action':'STOP' if name==PRIMARY else 'CONTINUE',
                    'controller_s':.5 if name.startswith('SelfAssess') else .01,
                    'overhead':{'generated_tokens':64,'input_tokens_submitted':12} if name.startswith('SelfAssess') else {}}
                    for name in names}
                states.append({'state_id':str(i),'state':state,'eligible':['STOP','CONTINUE'],
                               'eligibility_s':.02,'policies':policies})
                for repeat in (0,1):
                    for action in ('STOP','CONTINUE'):
                        rollouts.append({'state_id':str(i),'problem_id':str(i),'action':action,
                            'repeat':repeat,'seed':repeat,'correct':bool(i!=1 and (action=='CONTINUE' or repeat==0)),
                            'status':'ok','cost':{'complete':True,'generated_tokens':10 if action=='STOP' else 30,
                            'input_tokens_submitted':4,'solver_s':2.,'tool_calls':0,'tool_s':0.}})
            manifest={'purpose':'compare','status':'complete','fixture_only':True,
                      'dataset':{'ids':['0','1','2']},'settings':{'repeats':2},'frozen_models':dict.fromkeys(names,{})}
            (root/'manifest.json').write_text(json.dumps(manifest))
            for name,rows in (('states',states),('rollouts',rollouts),('errors',[])):
                (root/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            report=analyze(root,samples=100,fixture_preview=True)
            points={p['name']:p for p in report['points']}
            self.assertAlmostEqual(points['SelfAssess_lambda_0.1']['full_generated_tokens'],96.)
            self.assertAlmostEqual(points['SelfAssess_lambda_0.1']['full_solver_s'],3.52)
            target=next(r for r in report['quality_targets'] if r['target_accuracy']==.8)
            self.assertIsNone(target['ours']['minimum_mean_cost'])
            self.assertIsNone(target['all_baselines']['minimum_mean_cost'])
            self.assertIsNone(target['saving_fraction']['mean'])
            self.assertIsNone(target['saving_fraction']['bootstrap_95'])
            self.assertLess(target['all_baselines']['feasible_resample_fraction'],1.)
            self.assertFalse(report['prespecified_primary_paired_comparisons']['CONTINUE_ELSE_STOP']['utility']['bootstrap_95']['low'] is None)
            manifest['status']='interrupted_or_rejected'
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'incomplete'):
                analyze(root,samples=10,fixture_preview=True)


if __name__=='__main__': unittest.main()
