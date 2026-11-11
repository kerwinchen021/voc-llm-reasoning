import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scripts.lora_study_design import BASELINE, PRIMARY, REGISTRY, configurations, runtime_guard, test_size
from scripts.measure_lora_study import select
from scripts.import_lora_archive import accepted
from scripts.analyze_joint_v2 import groups,objective_groups,direct_contrast
from voc_controller.state import State


class LoraStudyProtocolTests(unittest.TestCase):
    def test_grouping_keeps_the_accuracy_only_lora_as_an_objective_control(self):
        points=[{'configuration_id':c['configuration_id']} for c in configurations()]
        families=groups(points,configurations)
        self.assertEqual(len(families['LoRA VoC']),4);self.assertEqual(len(families['All baselines']),8)
        ours,controls=objective_groups(points,configurations)
        self.assertEqual(len(ours),3);self.assertEqual(len(controls),9)
        accuracy=next(i for i,c in enumerate(configurations()) if c.get('mode')=='accuracy_only')
        self.assertIn(accuracy,controls)
        means=np.array([[.75,500.,.0005,10.],[.75,1000.,.001,20.]])
        contrast=direct_contrast(['new','old'],means,np.repeat(means[None],10,axis=0),0,1)
        self.assertEqual(contrast['accuracy_difference_pp'],0.)
        self.assertEqual(contrast['gpu_dollar_saving_percent'],50.)
        self.assertEqual(contrast['latency_saving_percent_interval']['bootstrap_95'],[50.,50.])
    def test_unsealed_confirmation_batches_and_logs_remain_opaque(self):
        for name in ('test/model/batches.jsonl', 'test.log'):
            self.assertFalse(accepted(name, 'choices'))
            self.assertFalse(accepted(name, 'training'))
            self.assertTrue(accepted(name, 'full'))
        self.assertTrue(accepted('test/model/states.jsonl', 'choices'))
        self.assertTrue(accepted('model/outer-0/adapter_and_head.safetensors', 'choices'))
        self.assertFalse(accepted('test/model/states.jsonl', 'training'))
    def test_budget_carries_closed_history_and_reserves_and_rejects_an_unfinishable_study(self):
        r = runtime_guard(51.1, 1.1)
        self.assertEqual(r['prior_closed_planning_usd'], 51.1)
        self.assertAlmostEqual(r['prior_planning_with_reserve_usd'], 51.2)
        self.assertLessEqual(r['worst_project_planning_usd'] + r['shutdown_margin_usd'], 55.)
        self.assertEqual(r['provider_seconds_limit'] - r['guest_seconds_limit'], 600)
        self.assertFalse(r['allowance_reset'])
        for prior in (53.5, 55., -1.):
            with self.assertRaises(ValueError): runtime_guard(prior, 1.1)

    def test_runtime_size_has_no_accuracy_input_and_returns_no_test_if_even64_cannot_finish(self):
        self.assertEqual(test_size(400., 10000.)['questions'], 128)
        self.assertEqual(test_size(400., 7000.)['questions'], 96)
        self.assertEqual(test_size(400., 5000.)['questions'], 64)
        self.assertEqual(test_size(400., 4000.)['questions'], 0)

    def test_prospective_bank_is_nested_and_excludes_the_entire_original_bank_and_training(self):
        r = json.loads(REGISTRY.read_text())
        def rows(name):
            return [json.loads(s) for s in (REGISTRY.parent/name).read_text().splitlines()]
        bank = rows('test128.jsonl')
        self.assertEqual(rows('test64.jsonl'), bank[:64]); self.assertEqual(rows('test96.jsonl'), bank[:96])
        previous = Path('examples/cohorts/joint-voc-20261111')
        old_keys = set()
        for path in previous.glob('*.jsonl'):
            old_keys.update(' '.join(json.loads(line)['question'].split()) for line in path.read_text().splitlines())
        self.assertFalse(old_keys & {' '.join(q['question'].split()) for q in bank})
        self.assertFalse(r['prior_v2_test_outcomes_opened_at_registration'])
        self.assertEqual(r['configurations'], configurations())
        ids = {c['configuration_id'] for c in configurations()}
        self.assertEqual(len(ids), 12); self.assertIn(PRIMARY, ids); self.assertIn(BASELINE, ids)

    def test_frozen_v2_and_lora_use_their_own_unchanged_model_and_allocator(self):
        state = State('a', '12 pens.', (1,), (2,)*256, '1 + 1 = 2.', 'length', 5632, 42, 0., 0.)
        models = {'joint_v2': {'marker': 'old'}, 'lora': {'marker': 'new'}}
        response = (['CONTINUE512'], [{}], {}, {})
        with patch('scripts.measure_lora_study.choose', return_value=response) as old, \
             patch('scripts.measure_lora_study.budgeted_choose', return_value=response) as new:
            v2 = next(c for c in configurations() if c['family'] == 'joint_v2')
            lora = next(c for c in configurations() if c['configuration_id'] == PRIMARY)
            select(v2, [state], np.zeros((1, 1024)), models, 2., .3)
            self.assertIs(old.call_args.args[0], models['joint_v2']); self.assertEqual(old.call_args.kwargs['mode'], 'guarded')
            self.assertFalse(new.called)
            select(lora, [state], np.zeros((1, 1024)), models, 2., .3)
            self.assertIs(new.call_args.args[0], models['lora']); self.assertEqual(new.call_args.kwargs['mode'], 'budgeted')
            self.assertEqual(new.call_args.kwargs['feature_seconds'], .3)


if __name__ == '__main__': unittest.main()
