import json
from pathlib import Path
import tempfile
import unittest
from scripts.train_lora_action_values import accuracy_only_diagnostic, design
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE
from voc_controller.state import State


class LoraTrainingDesignTests(unittest.TestCase):
    def test_complete_question_blocks_and_old_cache_are_isolated_from_outer_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); package = root/'package'; package.mkdir()
            rows = [{'question_key': f'Question {i}', 'state': {'problem_id': str(i)}} for i in range(512)]
            old = root/'old.json'; old.write_text(json.dumps({'items': rows[:384]}))
            (package/'new-training-items.json').write_text(json.dumps(rows[384:]))
            manifest = {'status': 'complete', 'purpose': 'joint_voc_v2_training'}
            (package/'manifest.json').write_text(json.dumps(manifest))
            _, _, folds = design(package, old)
            seen = []
            for fold in folds:
                self.assertTrue(set(range(384)) <= set(fold['fit']))
                self.assertFalse(set(fold['fit']) & set(fold['validation']))
                self.assertEqual(len(fold['validation']), 32)
                for start in range(384, 512, 8):
                    self.assertIn(len(set(range(start, start+8)) & set(fold['validation'])), (0, 8))
                seen.extend(fold['validation'])
            self.assertEqual(sorted(seen), list(range(384, 512)))
            manifest['partial_source_derivative'] = True
            (package/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                design(package, old)

    def test_diagnostic_action_uses_prediction_even_when_observed_labels_prefer_another_action(self):
        state = State('a', 'How many pens?', (1,), (2,)*256, '2 + 2 = 4.', 'length', 5632, 42, 0., 0.)
        items = [{'state': state.to_dict(), 'observed': {a: [0. if a == 'STOP' else 1., .5, 1.] for a in ACTION_IDS}}]
        predicted = {'a': {a: {'probability': .9 if a == 'STOP' else .5, 'action_tokens': 512.} for a in ACTION_IDS}}
        result = accuracy_only_diagnostic(items, predicted, [0])
        self.assertEqual(result['mc_accuracy'], 0.)
        self.assertEqual(result['reference_mc_accuracy'], 1.)
        self.assertEqual(result['accuracy_delta_pp'], -100.)
        self.assertEqual(result['action_counts']['STOP'], 1)


if __name__ == '__main__':
    unittest.main()
