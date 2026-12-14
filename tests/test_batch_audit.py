import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.audit_batch_study import trace_check
from scripts.import_batch_archive import accepted, import_archive


class BatchAuditTests(unittest.TestCase):
    def test_choices_import_never_accepts_heldout_outcomes(self):
        self.assertTrue(accepted('test/Fixed_0_batch_8/states.jsonl', 'choices'))
        self.assertTrue(accepted('test/BatchVoC_cost_0_latency_0_batch_8/features.npy', 'choices'))
        self.assertFalse(accepted('test/Fixed_0_batch_8/batches.jsonl', 'choices'))
        self.assertFalse(accepted('test/Fixed_0_batch_8/states.jsonl', 'training'))
        self.assertTrue(accepted('timing16/Fixed_0_batch_8/batches.jsonl', 'choices'))
        with self.assertRaises(ValueError):
            accepted('../test/batches.jsonl', 'full')

    def test_full_import_rejects_missing_seal_before_opening_archive(self):
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'pushed pre-outcome'):
                import_archive(Path(d) / 'does-not-exist.tar.gz', d, 'unread', 'full')

    def test_trace_checks_exact_request_and_completion(self):
        submitted = {'event': 'submitted', 'request_id': 'toy', 'enqueued_s': 1., 'submitted_s': 2.,
                     'prefix_sha256': 'exact-hash', 'budget': 128, 'seed': 42, 'reasoning': True}
        finished = {'event': 'finished', 'request_id': 'toy', 'finished_s': 3., 'resolved_s': 3.001, 'token_count': 9}
        batch = {'engine_trace': [submitted, finished]}
        expected = [('exact-hash', 128, 42, True, 9)]
        self.assertAlmostEqual(trace_check(batch, expected), .001)
        with self.assertRaisesRegex(ValueError, 'prefixes'):
            trace_check(batch, [('different', 128, 42, True, 9)])
        with self.assertRaisesRegex(ValueError, 'Unfinished'):
            trace_check({'engine_trace': [submitted]}, expected)


if __name__ == '__main__':
    unittest.main()
