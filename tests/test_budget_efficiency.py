import copy
import unittest

from scripts.compare_budget_efficiency import summarize


class EfficiencyComparisonTests(unittest.TestCase):
    def fixture(self):
        policies={'Fixed_0':([0,0,1,1],100),'Fixed_1536':([0,1,1,1],200),
                  'BudgetVoC_cap_1536_lambda_0':([0,1,1,1],200),
                  'BudgetVoC_cap_1536_lambda_0.1':([0,1,1,1],200),
                  'BudgetVoC_cap_1536_lambda_0.8':([0,0,1,1],100)}
        points=[{'name':name,'accuracy':sum(a)/4,'full_generated_tokens':cost,
                 'full_solo_seconds':cost/10} for name,(a,cost) in policies.items()]
        rows=[{'state_id':str(i),'policy':name,'accuracy':a[i],
               'full_generated_tokens':cost,'full_solo_seconds':cost/10}
              for i in range(4) for name,(a,cost) in policies.items()]
        return points,rows

    def test_identical_candidate_cannot_gain_by_frontier_selection_or_resampling(self):
        points,rows=self.fixture();report=summarize(points,question_rows=rows,samples=200)
        self.assertEqual(report['groups']['Accuracy-only / original heads'],['BudgetVoC_cap_1536_lambda_0'])
        for row in report['same_quality']:
            if row['target_accuracy']<.8:
                self.assertAlmostEqual(row['saving_percent'],0.)
                self.assertIsNone(row['saving_uncertainty']['bootstrap_95'])
                self.assertLess(row['saving_uncertainty']['feasible_resample_fraction'],1.)
            else:self.assertIsNone(row['saving_percent'])
        for row in report['same_resource']:
            self.assertAlmostEqual(row['accuracy_advantage_pp'],0.)
            self.assertEqual(row['uncertainty']['bootstrap_95'],[0.,0.])

    def test_missing_or_modified_paired_rows_are_rejected(self):
        points,rows=self.fixture();changed=copy.deepcopy(rows);changed[0]['full_generated_tokens']+=1
        with self.assertRaisesRegex(ValueError,'differ'):summarize(points,question_rows=changed,samples=10)
        with self.assertRaisesRegex(ValueError,'Incomplete'):summarize(points,question_rows=rows[:-1],samples=10)
        with self.assertRaisesRegex(ValueError,'Duplicate'):summarize(points,question_rows=rows+[rows[0]],samples=10)

    def test_resource_backbones_remain_separate_from_the_matched_method_comparison(self):
        from scripts.plot_resource_comparisons import groups_for
        names=['Qwen/Qwen3-0.6B::Fixed_0_batch_1',
               'Qwen/Qwen3-1.7B::Fixed_0_batch_1',
               'Qwen/Qwen3-0.6B::BudgetVoC_lambda_0.1_batch_1',
               'Qwen/Qwen3-0.6B::FullBudgetVoC_lambda_0.1_batch_1']
        groups=groups_for([{'configuration_id':name} for name in names])
        self.assertEqual(len(groups['Same-backbone baselines']),2)
        self.assertEqual(len(groups['All measured baselines']),3)
        self.assertTrue(all(p['configuration_id'].startswith('Qwen/Qwen3-0.6B::')
                            for p in groups['Same-backbone baselines']))

    def test_all_correct_bootstrap_roundoff_does_not_invalidate_probabilities(self):
        points,rows=self.fixture()
        for point in points:point['accuracy']=1.
        rows=[{'state_id':str(i),'policy':p['name'],'accuracy':1.,
               'full_generated_tokens':p['full_generated_tokens'],'full_solo_seconds':p['full_solo_seconds']}
              for i in range(20) for p in points]
        report=summarize(points,question_rows=rows,samples=200)
        self.assertTrue(all(r['accuracy_advantage_pp']==0 for r in report['same_resource']))
        self.assertTrue(all(r['saving_percent']==0 for r in report['same_quality']))


if __name__=='__main__':unittest.main()
