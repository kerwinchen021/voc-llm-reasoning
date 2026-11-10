import unittest

from scripts.measure_cost_latency import measured_batch
from voc_baseline.data import Problem
from voc_baseline.inference import FixtureBackend


class CostLatencyMeasurementTests(unittest.TestCase):
    def test_complete_request_timing_includes_prefix_and_keeps_wrong_answer(self):
        states=[];backend=FixtureBackend()
        problems=[Problem('fixture:0','What is 2 + 2?','4','numeric_v2'),
                  Problem('fixture:1','What is 3 + 4?','7','numeric_v2')]
        cell={'policy':'Fixed_512','cap':512,'model_key':None,'batch_size':2,'configuration_id':'fixture-only'}
        batch=measured_batch(backend,problems,cell,{},'fixture-batch',0,states.append)
        self.assertEqual(batch['status'],'complete');self.assertTrue(batch['fixture_only'])
        self.assertEqual(batch['actual_batch_size'],2);self.assertEqual(len(states),2)
        self.assertEqual(sum(r['correct'] for r in batch['queries']),1)
        for row in batch['queries']:
            self.assertLessEqual(row['latency_seconds'],batch['wall_seconds'])
            self.assertEqual(row['full_generated_tokens'],256+row['action_record']['cost']['generated_tokens'])
            self.assertTrue(any(s['state_id']==row['state_id'] for s in states))

    def test_checkpoint_failure_is_preserved_as_failed_batch(self):
        class FailingFixture(FixtureBackend):
            def prepare(self,question):
                if question=='deliberate failure':raise RuntimeError('fixture failure')
                return super().prepare(question)
        cell={'policy':'Fixed_0','cap':0,'model_key':None,'batch_size':2,'configuration_id':'fixture-only'}
        problems=[Problem('fixture:0','What is 2 + 2?','4','numeric_v2'),
                  Problem('fixture:1','deliberate failure','0','numeric_v2')]
        batch=measured_batch(FailingFixture(),problems,cell,{},'fixture-batch',0,lambda row:None)
        self.assertEqual(batch['status'],'failed');self.assertEqual(batch['actual_batch_size'],2)
        self.assertEqual(len(batch['queries']),1);self.assertEqual(len(batch['errors']),1)
        self.assertGreater(batch['wall_seconds'],0.)


if __name__=='__main__':unittest.main()
