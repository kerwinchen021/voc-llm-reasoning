import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voc_baseline.inference import FixtureBackend
from voc_controller.__main__ import main
from voc_controller.pipeline import targets, read_jsonl
from voc_controller.seal import seal_choices, load_choices


class RepeatInvestmentTests(unittest.TestCase):
    def test_repeat_extension_preserves_prefixes_and_secondary_policy_cannot_read_outcomes(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)
            def configuration(name, questions):
                (root/f'{name}.jsonl').write_text(''.join(json.dumps({'id': f'{name}-{i}', 'question': q, 'answer': '4'})+'\n' for i, q in enumerate(questions)))
                (root/f'{name}-data.json').write_text(json.dumps({'backend': 'fixture', 'purpose': 'fixture',
                    'data': {'source': 'jsonl', 'path': f'{name}.jsonl', 'partition': 'all', 'limit': None}, 'answer_budget': 32}))
                spec = {'run_config': f'{name}-data.json', 'checkpoints': [8], 'remaining_tokens': 64,
                        'step_tokens': 8, 'repeats': 2, 'actions': ['STOP', 'CONTINUE', 'RESTART']}
                path = root/f'{name}.json'; path.write_text(json.dumps(spec))
                return path, spec
            train, spec = configuration('training', [f'What is 2 + 2? Train {i}' for i in range(30)])
            parent = root/'parent'
            main(['collect', '--config', str(train), '--output', str(parent)])
            before = {p.name: p.read_bytes() for p in parent.iterdir()}
            old_model = root/'old-model'
            main(['train', '--input', str(parent), '--output', str(old_model), '--epochs', '1', '--ensemble', '2'])
            extension = root/'extension.json'; extension.write_text(json.dumps({**spec, 'repeats': 4}))
            output = root/'extended'
            calls = []
            generate = FixtureBackend.generate
            def counting(backend, *args, **kwargs):
                calls.append(kwargs['reasoning'])
                return generate(backend, *args, **kwargs)
            with patch.object(FixtureBackend, 'generate', counting):
                main(['extend', '--config', str(extension), '--parent', str(parent), '--output', str(output)])
            self.assertEqual(len(calls), 30*2*5)  # no extra prefix calls
            self.assertEqual(before, {p.name: p.read_bytes() for p in parent.iterdir()})
            self.assertEqual((output/'states.jsonl').read_bytes(), before['states.jsonl'])
            old_rows = read_jsonl(parent/'rollouts.jsonl')
            new_rows = read_jsonl(output/'rollouts.jsonl')
            self.assertEqual(old_rows, new_rows[:len(old_rows)])
            self.assertEqual({r['repeat'] for r in new_rows}, {0, 1, 2, 3})
            self.assertEqual(len(targets(output, .1, 0.)[0]), 30)
            new_model = root/'new-model'
            main(['train', '--input', str(output), '--output', str(new_model), '--epochs', '1', '--ensemble', '2'])
            test, _ = configuration('test', ['What is 2 + 2? Unseen example'])
            comparison = root/'comparison'
            main(['compare', '--config', str(test), '--models', str(old_model/'model.json'), '--output', str(comparison)])
            # Sealing must work even when no reward/answer files are available.
            (comparison/'rollouts.jsonl').unlink()
            (comparison/'summary.json').unlink()
            sealed = root/'sealed'
            report = seal_choices(comparison, new_model/'model.json', sealed)
            self.assertEqual(report['training_repeats'], 4)
            self.assertEqual(len(read_jsonl(sealed/'choices.jsonl')), 1)
            self.assertEqual(report['name'], 'VoC_r4_lambda_0.1')
            metadata, choices = load_choices(comparison, sealed)
            self.assertEqual(metadata, report)
            self.assertEqual(len(choices), 1)
            original_choices = (sealed/'choices.jsonl').read_bytes()
            (sealed/'choices.jsonl').write_bytes(original_choices + b'\n')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                load_choices(comparison, sealed)
            (sealed/'choices.jsonl').write_bytes(original_choices)
            with self.assertRaisesRegex(ValueError, 'empty'):
                seal_choices(comparison, new_model/'model.json', sealed)
            # Mismatched data are rejected before the inference backend starts.
            changed = root/'changed.json'; changed.write_text(json.dumps({**spec, 'repeats': 4, 'step_tokens': 16}))
            with patch('voc_controller.pipeline.FixtureBackend', side_effect=AssertionError('must not load')):
                with self.assertRaises(SystemExit):
                    main(['extend', '--config', str(changed), '--parent', str(parent), '--output', str(root/'bad')])


if __name__ == '__main__':
    unittest.main()
