import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np

from scripts.measure_batch_voc import configurations,measured,persist_features
from voc_baseline.data import Problem
from voc_baseline.inference import FixtureBackend


class BatchMeasurementTests(unittest.TestCase):
    def test_feature_checkpoint_survives_interrupted_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'features.npy';original=np.ones((2,3),dtype=np.float32)
            persist_features(path,original)
            with patch('scripts.measure_batch_voc.np.save',side_effect=OSError('interrupted write')):
                with self.assertRaises(OSError):persist_features(path,np.zeros((4,3)))
            np.testing.assert_array_equal(np.load(path,allow_pickle=False),original)

    def test_dense_grid_contains_strong_controls_and_primary_point(self):
        grid=configurations();self.assertEqual(len(grid),59)
        self.assertEqual(sum(c['batch_size']==8 for c in grid),54)
        self.assertEqual(sum(c['family']=='batch' for c in grid),25)
        self.assertTrue(any(c['family']=='batch' and c['price']==.1 and c['latency_price']==.05 for c in grid))
        self.assertEqual(len({c['configuration_id'] for c in grid}),len(grid))

    def test_causal_choices_precede_generation_and_wrong_answers_remain(self):
        saved=[];backend=FixtureBackend()
        cell={'name':'fixture','configuration_id':'fixture','family':'fixed','budget':64,'batch_size':2}
        problems=[Problem('fixture:1','What is 2 + 2?','4','numeric_v2'),Problem('fixture:2','What is 3 + 4?','7','numeric_v2')]
        batch=measured(backend,problems,cell,{},None,'fixture-only',saved.append,lambda vectors:[])
        self.assertEqual(len(saved),2);self.assertEqual(sum(q['correct'] for q in batch['queries']),1)
        self.assertTrue(batch['fixture_only']);self.assertEqual(batch['gpu_count'],0)
        self.assertEqual(batch['feature_stage']['gpu_forward_calls'],0)
        for q in batch['queries']:
            self.assertLessEqual(q['latency_seconds'],batch['wall_seconds'])
            self.assertEqual(q['decision']['budget'],64)
            self.assertNotIn('correct',next(r for r in saved if r['state_id']==q['state_id']))


if __name__=='__main__':unittest.main()
