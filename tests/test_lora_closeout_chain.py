import json
from pathlib import Path
import tempfile
import unittest
from scripts.audit_compare_study import digest
from scripts.restart_lora_study import closed_account,source_paths


class LoraCloseoutChainTests(unittest.TestCase):
    def test_bundle_contains_the_full_training_and_quotes_but_no_independent_outcome_directory(self):
        paths=source_paths()
        self.assertIn('artifacts/joint-voc-20261111/run/training',paths)
        self.assertIn('artifacts/joint-voc-20261111/previous-action-training-items.json',paths)
        self.assertIn('artifacts/joint-voc-20261111/run/model/controller.json',paths)
        self.assertIn('artifacts/lora-voc-20261111',paths)
        self.assertFalse(any(p.endswith('/test') or p=='artifacts/joint-voc-20261111' for p in paths))

    def test_restart_duration_and_failed_request_reserve_are_both_carried_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); attempt = root/'attempt-000'; attempt.mkdir()
            before = attempt/'instance_before.json'; after = attempt/'instance_after.json'
            before.write_text(json.dumps({'creationTimestamp': '2026-11-01T00:00:00+00:00',
                'lastStartTimestamp': '2026-11-11T07:00:00+00:00'}))
            after.write_text(json.dumps({'status': 'TERMINATED', 'lastStopTimestamp': '2026-11-11T07:01:30+00:00'}))
            total = 41.910252621349656 + 90*1.1/3600 + .08
            record = {'prior_planning_usd': 41.910252621349656, 'current_planning_usd': total, 'invoice_claim': False,
                'allocations': [{'attempt_tag': 'attempt-000', 'rounded_allocated_seconds': 90, 'hourly_guard_usd': 1.1,
                    'private_before_sha256': digest(before), 'private_after_sha256': digest(after)}],
                'failed_requests': [{'request_wall_planning_reserve_usd': .08}]}
            path = root/'search_accounting.json'; path.write_text(json.dumps(record))
            self.assertAlmostEqual(closed_account(root)[1], total)
            record['current_planning_usd'] -= .08; path.write_text(json.dumps(record))
            with self.assertRaises(ValueError): closed_account(root)
            record['current_planning_usd'] = total; path.write_text(json.dumps(record))
            after.write_text(json.dumps({'status': 'RUNNING', 'lastStopTimestamp': '2026-11-11T07:01:30+00:00'}))
            record['allocations'][0]['private_after_sha256'] = digest(after); path.write_text(json.dumps(record))
            with self.assertRaises(ValueError): closed_account(root)


if __name__ == '__main__': unittest.main()
