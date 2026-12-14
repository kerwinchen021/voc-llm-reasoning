import unittest

from scripts.resource_prefix_diagnostics import summarize_prefixes


class ResourcePrefixDiagnosticTests(unittest.TestCase):
    def record(self, model, policy, question, reasoning):
        return {'configuration_id': model + '::' + policy, 'repeat': 0,
                'state': {'problem_id': question, 'prompt': [7, 8],
                          'reasoning': reasoning, 'reasoning_text': 'same text'}}

    def test_exact_tokens_detect_differences_even_when_text_matches(self):
        rows = [self.record('model', 'batch1', 'q1', [1]),
                self.record('model', 'batch8', 'q1', [2]),
                self.record('model', 'batch1', 'q2', [3]),
                self.record('model', 'batch8', 'q2', [3])]
        report = summarize_prefixes(rows)
        self.assertFalse(report['outcomes_used'])
        self.assertFalse(report['differences_filtered_out'])
        model = report['models']['model']
        self.assertEqual(model['differing_across_configurations'], 1)
        self.assertEqual(model['identical_across_all_configurations'], 1)
        self.assertEqual(model['pairwise_agreement'][0]['same_exact_prefix_questions'], 1)

    def test_backbones_with_the_same_question_are_kept_separate(self):
        rows = [self.record('small', 'fixed', 'q', [1]),
                self.record('large', 'fixed', 'q', [2])]
        report = summarize_prefixes(rows)
        self.assertEqual(set(report['models']), {'small', 'large'})
        self.assertEqual(report['models']['small']['differing_across_configurations'], 0)

    def test_missing_or_duplicate_configuration_coverage_is_rejected(self):
        first = self.record('model', 'batch1', 'q1', [1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize_prefixes([first, first])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            summarize_prefixes([first, self.record('model', 'batch8', 'q1', [1]),
                                self.record('model', 'batch1', 'q2', [1])])


if __name__ == '__main__':
    unittest.main()
