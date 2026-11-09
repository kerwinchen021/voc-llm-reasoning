import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('matplotlib'),'Optional analysis dependencies')
class AblationCostTests(unittest.TestCase):
    def test_local_dispatch_stays_separate_and_utility_uses_full_token_cost(self):
        from scripts.analyze_gain_ablations import analyze, PRIMARY
        from scripts.audit_compare_study import digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);comparison=root/'comparison';comparison.mkdir();sealed=root/'sealed';sealed.mkdir()
            name='Ablation_NoVerify_lambda_0.1'
            model=root/'NoVerify.json';model.write_text(json.dumps({'policy_name':name}))
            registry=root/'registry.json';registry.write_text(json.dumps({'test_outcomes_used':False,
                'models':{model.name:digest(model)},'original_model_sha256':'original'}))
            manifest={'frozen_models':{PRIMARY:{'sha256':'original'}}}
            (comparison/'manifest.json').write_text(json.dumps(manifest))
            items=[{'state_id':'s','eligible':['STOP','CONTINUE'],
                'state':{'question':'Question','reasoning':[1,2,3],'prompt':[0],'prefix_wall_s':5.},
                'policies':{PRIMARY:{'action':'CONTINUE'}}}]
            (comparison/'states.jsonl').write_text(json.dumps(items[0])+'\n')
            choices=[{'state_id':'s','action':'STOP','controller_s':99.}]
            (sealed/'choices.jsonl').write_text(json.dumps(choices[0])+'\n')
            (sealed/'manifest.json').write_text(json.dumps({'name':name,'model_sha256':digest(model),
                'comparison_manifest_sha256':digest(comparison/'manifest.json'),
                'comparison_states_sha256':digest(comparison/'states.jsonl'),
                'choices_sha256':digest(sealed/'choices.jsonl')}))
            rows=[{'state_id':'s','action':action,'correct':correct,'cost':{'generated_tokens':tokens,
                   'input_tokens_submitted':4,'solver_s':2.,'tool_calls':0,'tool_s':0.}}
                  for action,correct,tokens in [('STOP',False,10),('CONTINUE',True,20)] for _ in range(2)]
            proof={'sha256':{f:digest(comparison/f) for f in ('manifest.json','states.jsonl')}}
            # Raw validation has independent tests; here isolate the statistical
            # unit conversion and the cross-machine timing exclusion.
            with patch('scripts.analyze_gain_ablations.audit_collection',return_value=(manifest,items,rows,proof)):
                report=analyze([comparison],[sealed],registry,'pre-unblinding-commit','primary',samples=10)
            points={p['name']:p for p in report['points']};point=points[name]
            self.assertEqual(points[PRIMARY]['full_generated_tokens'],23.)
            self.assertEqual(point['full_generated_tokens'],13.)
            self.assertEqual(point['local_analysis_cpu_dispatch_mean_s'],99.)
            self.assertNotIn('full_solver_s',point)
            self.assertAlmostEqual(point['paired_vs_original']['token_utility']['mean_difference'],-1+.1*10/1024)
            self.assertEqual(report['analysis_role'],'supplementary-offline-ablation')


if __name__=='__main__':unittest.main()
