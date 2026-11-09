import unittest
from collections import Counter

from scripts.zc_counterfactual_ablation import matched_masks
from voc_controller.model import fit
from voc_controller.state import FEATURES


class SupervisionTests(unittest.TestCase):
    def test_matched_allocations_are_outcome_blind_and_reproducible(self):
        items = [{'state_id': str(i), 'partition': 'train',
                  'eligible': ['STOP', 'CONTINUE', 'RESTART'] + (['VERIFY'] if i >= 10 else [])}
                 for i in range(13)]
        items.append({'state_id': 'hidden', 'partition': 'validation', 'eligible': ['STOP', 'CONTINUE']})
        for seed in (11, 23):
            masks = matched_masks(items, seed)
            self.assertEqual(masks, matched_masks(items[::-1], seed))
            self.assertNotIn('hidden', masks['single'])
            self.assertNotIn('hidden', masks['paired'])
            self.assertTrue(all(len(actions) == 1 for actions in masks['single'].values()))
            self.assertTrue(all(len(actions) >= 2 for actions in masks['paired'].values()))
            counts = lambda m: Counter(a for actions in m.values() for a in actions)
            self.assertEqual(counts(masks['paired']), counts(masks['single']))
            self.assertEqual(sum(counts(masks['paired']).values()), 12)
            self.assertIn('VERIFY', counts(masks['paired']))

    def test_single_action_training_rows_require_explicit_sparse_mode(self):
        items = [{'state': {'question': str(i)}, 'partition': split, 'features': [0.] * len(FEATURES), 'q': q}
                 for i, (split, q) in enumerate([('train', {'STOP': .5}), ('train', {'CONTINUE': .8}),
                                                  ('validation', {'STOP': .4, 'CONTINUE': .6})])]
        with self.assertRaises(ValueError):
            fit(items, epochs=1, ensemble=1)
        model, _ = fit(items, partial_training_labels=True, epochs=1, ensemble=1)
        self.assertEqual(set(model.artifact['trained_actions']), {'STOP', 'CONTINUE'})
        items[-1]['q'] = {'CONTINUE': .6}
        with self.assertRaises(ValueError):
            fit(items, partial_training_labels=True, epochs=1, ensemble=1)
