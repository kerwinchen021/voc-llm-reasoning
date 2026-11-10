import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from scripts.measure_cost_latency import measured_batch,run
from tests.test_budget_sweep import toy_model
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

    def test_complete_fixture_grid_keeps_all_cells_and_is_never_real_gpu_data(self):
        class BatchFixture(FixtureBackend):
            def generate_many(self,requests):
                return [self.generate(p,b,s,reasoning=r) for p,b,s,r in requests]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'questions.jsonl'
            data.write_text(''.join(json.dumps({'id':'fixture:'+str(i),
                'question':'Case '+str(i)+': What is 2 + 2?','answer':'4','grader':'numeric_v2'})+'\n' for i in range(8)))
            config={'name':'fixture-only-resource-grid','backend':'fixture','purpose':'fixture','answer_budget':4096,
                'reasoning_budgets':[256],'seeds':[42],
                'data':{'source':'jsonl','split':'train','partition':'all','path':str(data),'limit':None}}
            (root/'data.json').write_text(json.dumps(config))
            (root/'run.json').write_text(json.dumps({'run_config':'data.json','checkpoints':[256],
                'remaining_tokens':5632,'step_tokens':1536,'repeats':1,'actions':['STOP','CONTINUE']}))
            (root/'model.json').write_text(json.dumps(toy_model()))
            with patch('voc_controller.pipeline.FixtureBackend',BatchFixture),contextlib.redirect_stdout(io.StringIO()):
                result=run(root/'run.json',root/'output',root/'model.json',root/'model.json')
            self.assertEqual(result['status'],'complete');self.assertTrue(result['fixture_only'])
            self.assertEqual(result['counts']['queries'],144);self.assertEqual(result['counts']['configuration_blocks'],18)
            batches=[json.loads(s) for s in (root/'output/batches.jsonl').read_text().splitlines()]
            self.assertTrue(all(b['fixture_only'] and b['gpu_count']==0 for b in batches))
            self.assertEqual({b['requested_batch_size'] for b in batches},{1,4,8})
            self.assertEqual(len((root/'output/states.jsonl').read_text().splitlines()),144)


if __name__=='__main__':unittest.main()
