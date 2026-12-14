import unittest

from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.diagnose_gain_study import oracle_diagnostics


class GainAuditTests(unittest.TestCase):
    def test_oracle_selection_cannot_reuse_the_held_out_repeat(self):
        report=oracle_diagnostics({'STOP':[1.,0.],'CONTINUE':[0.,1.]})
        self.assertEqual(report['same_repeat_optimistic_max'],.5)
        self.assertEqual(report['leave_one_repeat_out_score'],0.)
        self.assertEqual(report['leave_one_repeat_out_action_counts'],{'CONTINUE':1,'STOP':1})
        with self.assertRaises(ValueError):oracle_diagnostics({'STOP':[1.],'CONTINUE':[1.,0.]})

    def test_grade_provenance_token_ledger_and_numeric_structure(self):
        from dataclasses import asdict
        from voc_baseline.grading import grade_answer
        official={'test':[{'question':'A question','answer':'Work #### 70'}]}
        items=[{'state':{'problem_id':'gsm8k:test:0','question':'A question'}}]
        text=r'\boxed{\$70}'
        row={'problem_id':'gsm8k:test:0','answer':{'text':text,'token_ids':[1,2]},
             'continuation':{'token_ids':[3]},'cost':{'generated_tokens':3},
             **asdict(grade_answer(text,'70','numeric_v2'))}
        self.assertEqual(check_grades(items,[row],official,'numeric_v2'),1)
        with self.assertRaisesRegex(ValueError,'grading'):
            check_grades(items,[{**row,'correct':False}],official,'numeric_v2')
        with self.assertRaisesRegex(ValueError,'ledger'):
            check_grades(items,[{**row,'cost':{'generated_tokens':4}}],official,'numeric_v2')
        with self.assertRaisesRegex(ValueError,'question'):
            check_grades(items,[row],{'test':[{'question':'Different','answer':'#### 70'}]},'numeric_v2')
        self.assertLess(max_numeric_difference({'x':[.1,2]},{'x':[.1+1e-15,2]}),1e-12)
        with self.assertRaisesRegex(ValueError,'fields'):
            max_numeric_difference({'x':1},{'changed':1})


if __name__=='__main__':unittest.main()
