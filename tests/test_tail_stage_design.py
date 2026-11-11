import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from scripts.tail_stage_design import guard, train_size, configurations, REGISTRY
from scripts.collect_tail_stage import contexts
from scripts.train_tail_stage import partitions
from scripts.run_tail_stage_cloud import source_paths, commit


class TailStageDesignTests(unittest.TestCase):
    def test_identical_committed_price_configuration_is_a_successful_noop(self):
        with patch('scripts.run_tail_stage_cloud.subprocess.run', side_effect=[
            SimpleNamespace(returncode=0), SimpleNamespace(returncode=0)]) as run:
            commit(['price.json'], 'unchanged price')
        self.assertEqual(run.call_count, 2)
        self.assertFalse(any('commit' in c.args[0] for c in run.call_args_list))

    def test_changed_price_is_committed_and_pushed_before_requesting_a_gpu(self):
        with patch('scripts.run_tail_stage_cloud.subprocess.run', side_effect=[
            SimpleNamespace(returncode=0), SimpleNamespace(returncode=1),
            SimpleNamespace(returncode=0), SimpleNamespace(returncode=0)]) as run:
            commit(['price.json'], 'changed price')
        self.assertEqual(run.call_args_list[-2].args[0][:2], ['git', 'commit'])
        self.assertEqual(run.call_args_list[-1].args[0], ['git', 'push', 'origin', 'panfeng-jiang'])

    def test_guard_carries_prior_expenses_and_stays_inside_both_limits(self):
        for rate in (1., 1.1):
            for failures in (0., .1):
                g = guard(53.40472484357188, rate, failures)
                self.assertLessEqual(g['worst_cumulative_planning_usd']-g['prior_closed_planning_usd'], 5.+1e-9)
                self.assertLess(g['worst_cumulative_planning_usd'], 60)
                self.assertEqual(g['provider_seconds_limit']-g['guest_seconds_limit'], 600)
                self.assertFalse(g['stage_b_authorized']); self.assertFalse(g['allowance_reset'])
        for prior in (0., 59.9, 60.):
            with self.assertRaises(ValueError): guard(prior, 1.1)

    def test_runtime_sizing_uses_no_accuracy_or_partial_bank(self):
        self.assertEqual(train_size(400, 12000)['questions'], 128)
        self.assertEqual(train_size(600, 12500)['questions'], 96)
        self.assertEqual(train_size(900, 12500)['questions'], 64)
        self.assertEqual(train_size(1000, 10000)['questions'], 0)
        self.assertFalse(train_size(600, 12500)['accuracy_input_used'])

    def test_each_context_has_two_paired_uniform_repeats_and_mixed_actions(self):
        rows = contexts(0); self.assertEqual(len(rows), 20)
        self.assertEqual(sum(k == 'uniform' for k, a, r in rows), 12)
        self.assertEqual(sum(k != 'uniform' for k, a, r in rows), 8)
        self.assertEqual(rows, contexts(0)); self.assertNotEqual(rows, contexts(1))

    def test_partitions_never_fit_a_held_new_training_question(self):
        for n in (64, 96, 128):
            parts = partitions(512, n)
            self.assertEqual(sorted(i for p in parts for i in p['validation']), list(range(512, 512+n)))
            for p in parts:
                self.assertFalse(set(p['fit']) & set(p['validation']))
                self.assertTrue(set(range(512)) <= set(p['fit']))

    def test_measurements_retain_strong_simple_controls_and_no_paper_reproduction_claim(self):
        cells = configurations(); self.assertEqual(len(cells), 10)
        self.assertIn('FixedVerify512_batch_8', [c['name'] for c in cells])
        self.assertIn('Fixed_1536_batch_8', [c['name'] for c in cells])
        self.assertEqual(sum(c['family'] == 'tail' for c in cells), 4)

    def test_prospective_cohorts_and_exact_runtime_bundle_dependencies(self):
        if not REGISTRY.exists(): self.skipTest('Prospective bank not prepared')
        reg = json.loads(REGISTRY.read_text())
        banks = {name: [json.loads(s) for s in (REGISTRY.parent/name).read_text().splitlines()]
            for name in ('train128.jsonl', 'smoke32.jsonl', 'timing8.jsonl')}
        self.assertEqual(len(banks['train128.jsonl']), 128); self.assertEqual(len(banks['smoke32.jsonl']), 32)
        old = json.loads(Path('artifacts/batch-tail-stage-a-20261111/old512-training-items.json').read_text())['items']
        keys = lambda rows: {' '.join(r['question'].split()) for r in rows}
        self.assertFalse(keys(banks['train128.jsonl']) & keys(banks['smoke32.jsonl']))
        self.assertFalse({r['question_key'] for r in old} & (keys(banks['train128.jsonl']) | keys(banks['smoke32.jsonl'])))
        self.assertEqual(banks['timing8.jsonl'], banks['train128.jsonl'][:8])
        self.assertEqual(reg['uniform_repeats'], 2)
        paths = source_paths()
        self.assertTrue(any(p.endswith('adapter_and_head.safetensors') for p in paths))
        self.assertTrue(any(p.endswith('old512-training-items.json') for p in paths))
        self.assertFalse(any('/test/' in p or '/smoke32/' in p for p in paths))


if __name__ == '__main__': unittest.main()
