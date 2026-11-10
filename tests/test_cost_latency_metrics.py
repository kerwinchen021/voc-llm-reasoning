import copy
import unittest

from scripts.cost_latency_metrics import summarize_batches


class CostLatencyTests(unittest.TestCase):
    def batches(self):
        # Synthetic unit-test timings only; never exported as experiment data.
        rows=[{'problem_id':str(i),'repeat':0,'latency_seconds':10.,'correct':bool(i%2),
               'full_generated_tokens':100,'status':'ok'} for i in range(4)]
        return [{'batch_id':'unit-'+str(i),'configuration_id':'serial','status':'complete',
                 'gpu_count':1,'wall_seconds':10.,'actual_batch_size':1,'requested_batch_size':1,'queries':[r]}
                for i,r in enumerate(rows)]+[{'batch_id':'unit-parallel','configuration_id':'parallel','status':'complete',
                 'gpu_count':1,'wall_seconds':12.,'actual_batch_size':4,'requested_batch_size':4,
                 'queries':[{**r,'latency_seconds':12.} for r in rows]}]

    def test_batch_cost_amortizes_but_observed_latency_does_not(self):
        report=summarize_batches(self.batches(),gpu_usd_per_hour=.36,cpu_memory_usd_per_hour=.36)
        points={p['configuration_id']:p for p in report['configurations']}
        self.assertAlmostEqual(points['serial']['gpu_usd_per_query'],.001)
        self.assertAlmostEqual(points['parallel']['gpu_usd_per_query'],.0003)
        self.assertEqual(points['parallel']['request_latency_mean_seconds'],12.)
        self.assertEqual(points['serial']['request_latency_mean_seconds'],10.)
        self.assertAlmostEqual(points['parallel']['gpu_cpu_memory_usd_per_query'],.0006)
        self.assertEqual(points['serial']['accuracy'],points['parallel']['accuracy'])
        self.assertIsNone(summarize_batches(self.batches())['configurations'][0]['gpu_usd_per_query'])

    def test_lost_failed_or_mismatched_questions_are_rejected(self):
        cases=self.batches();cases[-1]['actual_batch_size']=3
        with self.assertRaisesRegex(ValueError,'silently dropped'):summarize_batches(cases)
        cases=self.batches();cases[-1]['queries'][0]['status']='runtime_error'
        with self.assertRaisesRegex(ValueError,'error benchmark'):summarize_batches(cases)
        cases=copy.deepcopy(self.batches());cases[-1]['queries'][0]['problem_id']='different'
        with self.assertRaisesRegex(ValueError,'same question'):summarize_batches(cases)


if __name__=='__main__':unittest.main()
