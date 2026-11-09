import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_compare_study import digest
from scripts.diagnose_gain_study import diagnose, value_calibration
from voc_baseline.inference import derived_seed
from voc_controller.state import State


class MathDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.models = self.root / 'models'
        self.models.mkdir()
        model = self.models / 'gain.json'
        self.gain = 'Gain'
        self.meta = 'SelfAssess'
        model.write_text(json.dumps({
            'policy_name': self.gain, 'family': 'gain_cost_v1',
            'fallback': 'STOP', 'risk_width': {'STOP': 0, 'CONTINUE': 0.02},
        }))
        (self.models / 'unused.json').write_text(json.dumps({'policy_name': 'AnotherPrice'}))
        state = State('q1', 'Simplify x/x for nonzero x.', (1,), (2,), 'Consider x',
                      'length', 4608, 42, .01)
        self.manifest = {
            'purpose': 'compare', 'status': 'complete', 'fixture_only': False,
            'graders': ['math'], 'versions': {'math-verify': '0.9.0'},
            'run_config': {'purpose': 'evaluation', 'answer_budget': 4096,
                           'data': {'source': 'math500', 'split': 'test', 'partition': 'all',
                                    'revision': 'pinned-revision'}},
            'dataset': {'source': 'HuggingFaceH4/MATH-500', 'ids': [state.problem_id],
                        'resolved_revision': 'pinned-revision'},
            'settings': {'actions': ['STOP', 'CONTINUE'], 'step_tokens': 512, 'repeats': 2},
            'frozen_models': {
                self.gain: {'family': 'gain_cost_v1', 'penalty': 0.1, 'sha256': digest(model)},
                self.meta: {'family': 'single_call_self_assessment', 'penalty': 0.1},
            },
        }
        predictions = {'STOP': {'mean': -0.1, 'probability': 0.0, 'tokens': 1024},
                       'CONTINUE': {'mean': 0.4, 'probability': 0.5, 'tokens': 1024}}
        item = {'state_id': state.id, 'state': state.to_dict(), 'eligible': ['STOP', 'CONTINUE'],
                'policies': {self.gain: {'action': 'CONTINUE', 'predictions': predictions},
                             self.meta: {'action': 'CONTINUE', 'predictions': {},
                                         'overhead': {'generated_tokens': 64}}}}
        rows = []
        for repeat in range(2):
            for action in item['eligible']:
                rows.append(dict(state_id=state.id, problem_id=state.problem_id, action=action,
                                 repeat=repeat, seed=derived_seed(42, state.id, f'rollout:{repeat}'),
                                 cost=dict(complete=True, generated_tokens=1024, tool_s=0),
                                 status='ok', correct=action == 'CONTINUE' and repeat == 0,
                                 answer=None, verification=None))
        for filename, values in [('states.jsonl', [item]), ('rollouts.jsonl', rows), ('errors.jsonl', [])]:
            (self.root / filename).write_text(''.join(json.dumps(row) + '\n' for row in values))

    def diagnose(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))
        return diagnose(self.root, self.models)['models']

    def test_value_calibration_and_token_adjusted_oracle_regret(self):
        models = self.diagnose()
        gain, meta = models[self.gain], models[self.meta]
        calibration = gain['action_value_calibration']
        self.assertEqual(calibration['state_actions'], 2)
        self.assertAlmostEqual(calibration['mean_absolute_bin_gap'], 0)
        self.assertAlmostEqual(calibration['bins'][0]['mean_observed_utility'], -0.1)
        self.assertAlmostEqual(gain['value_rmse_vs_noisy_action_means'], 0)
        self.assertEqual(gain['empirical_relative_risk_width_coverage'], 1)
        self.assertAlmostEqual(gain['mean_gap_to_same_repeat_optimistic_oracle'], 0)
        self.assertAlmostEqual(gain['mean_gap_to_leave_one_repeat_out_diagnostic'], -0.5)
        self.assertIsNone(meta['action_value_calibration'])
        self.assertAlmostEqual(meta['mean_gap_to_same_repeat_optimistic_oracle'], .1 * 64 / 1024)

    def test_valid_profile_and_model_seal_required(self):
        self.manifest['graders'] = ['numeric_v2']
        with self.assertRaisesRegex(ValueError, 'math grader'):
            self.diagnose()
        self.manifest['graders'] = ['math']
        self.manifest['frozen_models'][self.gain]['sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'model seal'):
            self.diagnose()
        (self.models / 'gain.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing frozen'):
            self.diagnose()

    def test_bins_classify_edges_and_weight_by_observation_count(self):
        result = value_calibration([(-0.1, -0.1), (0.0, 0.1), (0.2, 0.5), (0.2, 0.1), (0.8, 0.7)])
        self.assertEqual([row['state_actions'] for row in result['bins']], [1, 1, 2, 0, 0, 1])
        self.assertAlmostEqual(result['mean_absolute_bin_gap'], 0.08)
        self.assertIsNone(value_calibration([]))
