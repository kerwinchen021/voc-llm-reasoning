import unittest

from scripts.import_budget_archive import accepted


class BudgetArchiveTests(unittest.TestCase):
    def test_pre_unblinding_stages_cannot_accept_test_outcome_files(self):
        for stage in ('training','choices'):
            for name in ('evaluation/rollouts.jsonl','evaluation/summary.json','evaluation/accuracy.json'):
                self.assertFalse(accepted(name,stage))
        self.assertTrue(accepted('training100/rollouts.jsonl','training'))
        self.assertFalse(accepted('evaluation/states.jsonl','training'))
        self.assertTrue(accepted('evaluation/states.jsonl','choices'))
        self.assertTrue(accepted('evaluation/rollouts.jsonl','full'))
        self.assertTrue(accepted('secondary-full-budget/choices.jsonl','choices'))
        self.assertTrue(accepted('secondary-full-budget/manifest.json','choices'))
        self.assertFalse(accepted('secondary-full-budget/rollouts.jsonl','choices'))
        self.assertFalse(accepted('secondary-full-budget/choices.jsonl','training'))
        for stage in ('training','choices','full'):
            for name in ('../escape.json','/absolute.json','evaluation/../../escape.json'):
                with self.assertRaisesRegex(ValueError,'Unsafe'):accepted(name,stage)


if __name__=='__main__':unittest.main()
