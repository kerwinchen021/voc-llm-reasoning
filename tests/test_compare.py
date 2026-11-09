import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voc_controller.__main__ import main
from voc_controller.pipeline import targets
from voc_controller.compare import summarize


class CompareTests(unittest.TestCase):
    def test_frozen_policy_evaluation_provenance_denominators_and_leakage_guard(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)
            def config(name, questions):
                (root/f'{name}.jsonl').write_text(''.join(json.dumps({'id': f'{name}-{i}', 'question': q, 'answer': '4'})+'\n' for i, q in enumerate(questions)))
                (root/f'{name}-data.json').write_text(json.dumps({
                    'backend': 'fixture', 'purpose': 'fixture',
                    'data': {'source': 'jsonl', 'path': f'{name}.jsonl', 'limit': None, 'partition': 'all'},
                    'answer_budget': 32}))
                path = root/f'{name}.json'
                path.write_text(json.dumps({'run_config': f'{name}-data.json', 'checkpoints': [8],
                                            'remaining_tokens': 64, 'step_tokens': 8, 'repeats': 2,
                                            'actions': ['STOP', 'CONTINUE', 'RESTART']}))
                return str(path)
            training = config('training', [f'What is 2 + 2? Training {i}' for i in range(30)])
            collection, fitted = root/'collection', root/'fitted'
            main(['collect', '--config', training, '--output', str(collection)])
            main(['train', '--input', str(collection), '--output', str(fitted), '--epochs', '1', '--ensemble', '2'])
            model = fitted/'model.json'
            before = model.read_bytes()
            evaluation = config('new', ['What is 2 + 2? New one', 'What is 3 + 4? New two'])
            output = root/'comparison'
            self.assertEqual(main(['compare', '--config', evaluation, '--models', str(model), '--output', str(output)]), 0)
            report = json.loads((output/'summary.json').read_text())
            manifest = json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['frozen_models']['VoC_lambda_0.1']['sha256'], hashlib.sha256(before).hexdigest())
            self.assertEqual(before, model.read_bytes())
            self.assertTrue(manifest['sealed_test_not_for_training'])
            self.assertEqual(report['saved_questions'], 2)
            self.assertFalse(report['score_ready_for_reporting'])  # fixture scores never count
            self.assertTrue(report['independent_of_fitting_questions'])
            self.assertEqual(len(report['policies']), 5)
            self.assertEqual(report['policies'][0]['accuracy'], .5)  # wrong answers stay in denominator
            points = {p['name']: p for p in report['policies']}
            for name, delta in report['paired_vs_continue'].items():
                self.assertAlmostEqual(delta['full_solver_s']['mean_difference'],
                                       points[name]['mean_full_solver_s'] -
                                       points['CONTINUE_ELSE_STOP']['mean_full_solver_s'], places=12)
            self.assertEqual(report, summarize(output))
            meta_output = root/'comparison-meta'
            main(['compare', '--config', evaluation, '--models', str(model), '--output', str(meta_output), '--self-assess'])
            meta_states = [json.loads(l) for l in (meta_output/'states.jsonl').read_text().splitlines()]
            meta_summary = json.loads((meta_output/'summary.json').read_text())
            meta_points = {p['name']: p for p in meta_summary['policies']}
            overhead = sum(r['policies']['SelfAssess_lambda_0.1']['overhead']['generated_tokens'] for r in meta_states)/2
            self.assertAlmostEqual(meta_points['SelfAssess_lambda_0.1']['mean_full_generated_tokens']-
                                   meta_points['CONTINUE_ELSE_STOP']['mean_full_generated_tokens'], overhead)
            self.assertTrue(all(r['policies']['SelfAssess_lambda_0.1']['action'] == 'CONTINUE' for r in meta_states))
            with self.assertRaisesRegex(ValueError, 'collection manifest'):
                targets(output, .1, 0.)  # test outcomes cannot be used as training labels
            with patch('voc_controller.pipeline.FixtureBackend', side_effect=AssertionError('backend must not load')):
                with self.assertRaises(SystemExit):
                    main(['compare', '--config', training, '--models', str(model), '--output', str(root/'overlap')])
            rows = (output/'rollouts.jsonl').read_text().splitlines()
            (output/'rollouts.jsonl').write_text('\n'.join(rows[:-1])+'\n')
            with self.assertRaisesRegex(ValueError, 'Missing paired'):
                summarize(output)


if __name__ == '__main__':
    unittest.main()
