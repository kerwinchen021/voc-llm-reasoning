from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from voc_baseline.data import Problem, partition_for
from voc_baseline.inference import FixtureBackend, Generation
from voc_controller.__main__ import main
from voc_controller.actions import execute
from voc_controller.budget import plan
from voc_controller.model import Controller, fit
from voc_controller.pipeline import collect, targets, utility
from voc_controller.state import ACTIONS, State, arithmetic, checkpoint, eligible, features, verification


class Capture(FixtureBackend):
    def __init__(self, finish='length', fail=False):
        self.calls = []
        self.finish, self.fail = finish, fail

    def generate(self, prefix, max_tokens, seed, *, reasoning):
        self.calls.append((list(prefix), max_tokens, seed, reasoning))
        if self.fail:
            raise RuntimeError('Simulated failure')
        if reasoning:
            return Generation([101, 102], '2 + 2 = 4', self.finish, .2)
        return Generation([201, 202], r'\boxed{4}', 'eos', .1)


def state(text='2 + 2 = 4', remaining=32, finish='length'):
    return State('p', 'What is 2 + 2?', (11, 12), (13, 14), text, finish, remaining, 42, .2)


class ActionTests(unittest.TestCase):
    def test_exact_tokens_and_common_answer_rng(self):
        s = state()
        stop, cont = Capture(), Capture()
        a = execute(stop, s, 'STOP', 8, 8, 99, ACTIONS)
        b = execute(cont, s, 'CONTINUE', 8, 8, 99, ACTIONS)
        self.assertEqual(stop.calls[0][0], [11, 12, 13, 14]+a['finalization_token_ids'])
        self.assertEqual(cont.calls[0][0], [11, 12, 13, 14])
        self.assertEqual(cont.calls[1][0], [11, 12, 13, 14, 101, 102]+b['finalization_token_ids'])
        self.assertEqual(stop.calls[0][2], cont.calls[1][2])
        self.assertEqual(b['cost']['generated_tokens'], 4)
        self.assertAlmostEqual(b['cost']['inference_s'], .3)
        self.assertEqual(b['cost']['input_tokens_submitted'], sum(len(c[0]) for c in cont.calls))
        self.assertEqual(s.reasoning, (13, 14))

    def test_masks_and_terminal_state(self):
        self.assertEqual(eligible(state(remaining=8), 8, 8), ['STOP'])
        self.assertEqual(eligible(state(finish='think_end'), 8, 8), ['STOP'])
        self.assertNotIn('VERIFY', eligible(state(text='Let x be unknown'), 8, 8))
        self.assertIn('VERIFY', eligible(state(), 8, 8))
        with self.assertRaises(ValueError):
            execute(Capture(), state(remaining=8), 'CONTINUE', 8, 8, 42, ACTIONS)

    def test_verify_and_restart_interventions(self):
        backend = Capture()
        row = execute(backend, state(text='2 + 2 = 5'), 'VERIFY', 8, 8, 42, ACTIONS)
        self.assertFalse(row['verification']['valid'])
        self.assertEqual(row['cost']['tool_calls'], 1)
        self.assertEqual(backend.calls[0][0][:4], [11, 12, 13, 14])
        fresh = Capture()
        execute(fresh, state(), 'RESTART', 8, 8, 42, ACTIONS)
        self.assertEqual(fresh.calls[0][0], fresh.prepare('What is 2 + 2?\nUse a different solution strategy. Start over independently.'))

    def test_failure_is_not_a_measured_outcome(self):
        row = execute(Capture(fail=True), state(), 'STOP', 8, 8, 42, ACTIONS)
        self.assertEqual(row['status'], 'runtime_error')
        self.assertFalse(row['cost']['complete'])
        eos = Capture(finish='eos')
        row = execute(eos, state(), 'CONTINUE', 8, 8, 42, ACTIONS)
        self.assertEqual(row['status'], 'premature_eos')
        self.assertEqual(len(eos.calls), 1)

    def test_safe_arithmetic_only(self):
        self.assertEqual(arithmetic('(1+2)/6'), arithmetic('0.5'))
        for expression in ('__import__("os")', '2**999999', 'x+1', '[1]', '1/0', '9'*121):
            with self.subTest(expression=expression), self.assertRaises((ValueError, ZeroDivisionError)):
                arithmetic(expression)
        self.assertIsNone(verification('x = 4'))
        self.assertTrue(verification('The answer is 2 + 2 = 4.')['valid'])
        self.assertTrue(verification('1/2 = 0.5')['valid'])

    def test_verify_inline_latex_currency_percent_and_chains(self):
        for text in (r'Total: $10 + $80 = $90, before the tip.',
                     r'Check: \(4 \times 20 = 80\).',
                     r'Half: \frac{1}{2} = 0.5.',
                     r'Tip: 20\% \times 90 = 18.',
                     'Revenue: 1,000 × 3 = 3,000 dollars.',
                     '2 + 2 = 4 = 4'):
            with self.subTest(text=text):
                self.assertTrue(verification(text)['valid'])
        self.assertFalse(verification(r'Tip: $90 × 20% = $0.20.')['valid'])
        self.assertFalse(verification('2 + 2 = 4 = 5')['valid'])

    def test_verify_does_not_check_partial_unsupported_expressions(self):
        for text in ('2^3 = 8', '2 ** 3 = 8', 'sqrt(4) = 2',
                     '3 apples + 2 = 5', 'x + 2 = 5', '2 + x = 5',
                     '1 + 1 = 2e3', '1,2 = 12', '2 = 2,3',
                     '__import__("os").system("id") = 0', '1/0 = 0'):
            with self.subTest(text=text):
                self.assertIsNone(verification(text))

    def test_feature_invariance_to_gold_and_state_roundtrip(self):
        a = checkpoint(Capture(), Problem('p', 'q', '4', 'numeric'), 8, 32, 42)
        b = checkpoint(Capture(), Problem('p', 'q', '999', 'numeric'), 8, 32, 42)
        self.assertEqual(a.id, b.id)
        self.assertEqual(a.prompt, b.prompt)
        self.assertEqual(a.reasoning, b.reasoning)
        self.assertEqual(features(a), features(b))
        self.assertEqual(State.from_dict(a.to_dict()), a)
        self.assertEqual(State.from_dict(a.to_dict()).id, a.id)


class TrainingTests(unittest.TestCase):
    def items(self):
        rows = []
        for partition in ('train', 'validation'):
            for i in range(8):
                s = State(f'{partition}-{i}', f'{partition} question {i}', (1,), tuple(range(i+1)),
                          'Maybe\n2+2=4', 'length', 32, 42, 0.)
                rows.append({'state_id': s.id, 'state': s.to_dict(), 'features': features(s),
                             'partition': partition, 'eligible': ['STOP', 'CONTINUE'],
                             'q': {'STOP': .2, 'CONTINUE': .8}, 'standard_error': {}})
        return rows

    def test_fit_serialization_ranking_and_uncertainty(self):
        model, report = fit(self.items(), epochs=150, ensemble=3, fixture_only=True)
        item = self.items()[-1]
        prediction = model.predict(item['features'], item['eligible'])
        self.assertGreater(prediction['CONTINUE']['mean'], prediction['STOP']['mean'])
        self.assertLess(report['calibration']['CONTINUE']['mae'], .15)
        loaded = Controller(json.loads(json.dumps(model.artifact)))
        self.assertEqual(prediction, loaded.predict(item['features'], item['eligible']))
        action, _ = loaded.choose(State.from_dict(item['state']), item['eligible'], conservative=False)
        self.assertEqual(action, 'CONTINUE')
        loaded.artifact['advantage_calibration'] = {'CONTINUE': 1.}
        action, _ = loaded.choose(State.from_dict(item['state']), item['eligible'])
        self.assertEqual(action, 'STOP')

    def test_ablations_and_unknown_action_mask(self):
        model, _ = fit(self.items(), epochs=20, ensemble=2, no_budget=True, unpaired=True)
        vector = model.vector(self.items()[0]['features'])
        self.assertEqual(vector[2], 0.)
        self.assertTrue(model.artifact['ablation']['unpaired'])
        self.assertNotIn('VERIFY', model.predict(self.items()[0]['features'], ['STOP', 'VERIFY']))

    def test_budget_plan_upper_bound(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(plan(root/'configs/controller_pilot.json')['max_generated_tokens'], 263680)
        self.assertEqual(plan(root/'configs/controller_collect.json')['max_generated_tokens'], 5094400)
        multi = plan(root/'configs/controller_multibudget_pilot.json')
        self.assertEqual(multi['max_generated_tokens'], 279040)
        self.assertEqual(multi['max_states'], 120)
        self.assertEqual(multi['max_rollouts'], 600)

    def test_leakage_rejected_and_cost_units(self):
        rows = self.items()
        rows[-1]['state']['question'] = rows[0]['state']['question']
        with self.assertRaises(ValueError):
            fit(rows)
        self.assertAlmostEqual(utility({'correct': True, 'cost': {'generated_tokens': 1024, 'tool_s': .5}}, .1, 2.), .8)

    def test_paired_uncertainty_cancels_shared_value_error(self):
        model, _ = fit(self.items(), epochs=80, ensemble=3)
        # Common offset makes absolute-value calibration poor but leaves the
        # action difference intact. Selection must use paired differences.
        model.artifact['calibration'] = {'STOP': 100., 'CONTINUE': 100.}
        model.artifact['advantage_calibration'] = {'CONTINUE': .05}
        chosen, _ = model.choose(State.from_dict(self.items()[-1]['state']), ['STOP', 'CONTINUE'])
        self.assertEqual(chosen, 'CONTINUE')

    def test_multiple_budgets_reuse_checkpoint_and_mask_actions(self):
        from voc_baseline.config import RunConfig
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            config = RunConfig(answer_budget=8, seeds=[42])
            spec = {'checkpoints': [8], 'remaining_tokens': 32, 'remaining_budgets': [8, 32],
                    'step_tokens': 8, 'repeats': 2, 'actions': ['STOP', 'CONTINUE']}
            backend = Capture()
            output = Path(directory)
            manifest = {'status': 'running'}
            with patch('voc_controller.pipeline.initialize', return_value=(config, spec,
                       [Problem('p', 'q', '4', 'numeric')], backend, output, manifest)):
                collect('unused', output)
            rows = [json.loads(line) for line in (output/'states.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['state']['reasoning'], rows[1]['state']['reasoning'])
            self.assertNotEqual(rows[0]['state_id'], rows[1]['state_id'])
            self.assertEqual(rows[0]['eligible'], ['STOP'])
            self.assertEqual(rows[1]['eligible'], ['STOP', 'CONTINUE'])
            # One checkpoint call plus the two CONTINUE repeats, no re-generation
            # of checkpoints for different remaining budgets.
            self.assertEqual(sum(call[3] for call in backend.calls), 3)

    def test_cli_end_to_end_fixture_and_online_overlap_guard(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)
            def configs(name, questions, partition='all'):
                data = root / f'{name}.jsonl'
                data.write_text(''.join(json.dumps({'id': f'{name}-{i}', 'question': q, 'answer': '4'})+'\n' for i, q in enumerate(questions)))
                run = {'backend': 'fixture', 'purpose': 'fixture', 'data': {'source': 'jsonl', 'path': data.name, 'split': 'development', 'partition': partition, 'limit': None}, 'answer_budget': 32}
                (root/f'{name}-data.json').write_text(json.dumps(run))
                spec = {'run_config': f'{name}-data.json', 'checkpoints': [8], 'remaining_tokens': 64, 'step_tokens': 8, 'repeats': 2, 'actions': ['STOP', 'CONTINUE', 'RESTART']}
                path = root/f'{name}.json'
                path.write_text(json.dumps(spec))
                return str(path)
            qs = [f'What is 2 + 2? Example {i}' for i in range(30)]
            self.assertEqual({partition_for(q) for q in qs}, {'train', 'validation'})
            config = configs('collect', qs)
            collection = root/'collection'
            self.assertEqual(main(['collect', '--config', config, '--output', str(collection)]), 0)
            items, manifest = targets(collection, .1, 0)
            self.assertEqual(len(items), 30)
            # Real Linux rollouts must be trainable on macOS despite libm ulps.
            state_path = collection/'states.jsonl'
            original_states = state_path.read_text()
            saved = [json.loads(line) for line in original_states.splitlines()]
            saved[0]['features'][0] = math.nextafter(saved[0]['features'][0], math.inf)
            state_path.write_text(''.join(json.dumps(row)+'\n' for row in saved))
            self.assertEqual(len(targets(collection, .1, 0)[0]), 30)
            for replacement in (saved[0]['features'][0]+.001, float('nan'), True):
                saved[0]['features'][0] = replacement
                state_path.write_text(''.join(json.dumps(row)+'\n' for row in saved))
                with self.assertRaises(ValueError):
                    targets(collection, .1, 0)
            state_path.write_text(original_states)
            trained = root/'trained'
            self.assertEqual(main(['train', '--input', str(collection), '--output', str(trained), '--epochs', '10', '--ensemble', '2']), 0)
            online = configs('test', ['What is 2 + 2? New independent problem'])
            self.assertEqual(main(['evaluate', '--config', online, '--model', str(trained/'model.json'), '--output', str(root/'eval')]), 0)
            report = json.loads((root/'eval'/'summary.json').read_text())
            self.assertEqual(report['accuracy'], 1.)
            self.assertFalse(report['score_ready_for_reporting'])
            before = (root/'eval'/'manifest.json').read_bytes()
            with self.assertRaises(SystemExit):
                main(['evaluate', '--config', online, '--model', str(trained/'model.json'), '--output', str(root/'eval')])
            self.assertEqual(before, (root/'eval'/'manifest.json').read_bytes())
            with self.assertRaises(SystemExit):
                main(['evaluate', '--config', config, '--model', str(trained/'model.json'), '--output', str(root/'overlap')])
            # Overlap rejection happens before inference backend initialization.
            with patch('voc_controller.pipeline.FixtureBackend', side_effect=AssertionError('backend must not load')):
                with self.assertRaises(SystemExit):
                    main(['evaluate', '--config', config, '--model', str(trained/'model.json'), '--output', str(root/'preflight')])
            # Missing/duplicate or incomplete outcomes cannot silently become targets.
            path = collection/'rollouts.jsonl'
            lines = path.read_text().splitlines()
            for change in ({'state_id': 'unknown'}, {'action': 'VERIFY'}, {'repeat': 99}, {'seed': -1}, {'correct': 'false'}, {'fixture_only': False}):
                altered = [json.loads(line) for line in lines]
                altered[1].update(change)
                path.write_text(''.join(json.dumps(row)+'\n' for row in altered))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    targets(collection, .1, 0)
            path.write_text('\n'.join(lines[:-1])+'\n')
            with self.assertRaises(ValueError):
                targets(collection, .1, 0)


if __name__ == '__main__':
    unittest.main()
