import unittest
from scripts.paired_repair_head import paired_counts


class ConditionalPairTests(unittest.TestCase):
    def fixture(self):
        items=[dict(state=dict(problem_id='q'),observed={a:[] for a in ('STOP','CONTINUE128','CONTINUE512')})]
        labels={'STOP':[False,False,True,True],'CONTINUE128':[True,False,False,True],'CONTINUE512':[True]*4}
        batches=[dict(kind='uniform',target_action_id=a,repeat=k,queries=[dict(state=dict(problem_id='q'),correct=v,decision=dict(action_id=a))])
            for a,values in labels.items() for k,v in enumerate(values)]
        return items,batches

    def test_conditional_factorization_recovers_marginal_action_success(self):
        items,batches=self.fixture();counts=paired_counts(items,batches)[0];p0=.5
        for a,expected in [('CONTINUE128',.5),('CONTINUE512',1.)]:
            c=counts[a];gain=(1-p0)*c['repair_successes']/c['repair_trials']-p0*c['harm_successes']/c['harm_trials']
            self.assertAlmostEqual(p0+gain,expected)

    def test_unobserved_action_is_not_given_invented_joint_outcomes(self):
        items,batches=self.fixture();del items[0]['observed']['CONTINUE128']
        self.assertNotIn('CONTINUE128',paired_counts(items,batches)[0])

    def test_missing_or_duplicate_seed_prevents_conditional_training(self):
        items,batches=self.fixture()
        with self.assertRaisesRegex(ValueError,'Missing paired'):paired_counts(items,batches[:-1])
        with self.assertRaisesRegex(ValueError,'Duplicate paired'):paired_counts(items,batches+[batches[0]])

    def test_eight_repeats_require_all_eight_actual_outcomes(self):
        items,batches=self.fixture()
        with self.assertRaisesRegex(ValueError,'Missing paired'):paired_counts(items,batches,repeats=8)
        extra=[{**b,'repeat':b['repeat']+4} for b in batches]
        counts=paired_counts(items,batches+extra,repeats=8)[0]
        for row in counts.values():self.assertEqual(row['repair_trials']+row['harm_trials'],8)


if __name__=='__main__':unittest.main()
