"""Synthetic unit cases only; these are never stored as benchmark evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.external_controls import audit_case, choose_validation, values_for_repeats, seal, REGISTRATION
from scripts.deer_upstream import verified_source
from scripts.audit_compare_study import digest


class ExternalControlTests(unittest.TestCase):
    def test_minimum_cost_selection_and_infeasible_budget(self):
        lock = choose_validation({"short": [.6, 300], "good": [.8, 500], "costly": [.8, 600]}, .75, [200, 400, 600])
        self.assertEqual(lock["primary"], "good")
        self.assertTrue(lock["target_met"])
        self.assertIsNone(lock["frozen_token_recipes"]["200"])
        self.assertEqual(lock["frozen_token_recipes"]["400"], [["short", .5], ["good", .5]])
        self.assertNotIn("costly", lock["evaluation_menu"])
        self.assertEqual(json.loads(json.dumps(lock)), lock)

    def test_unattainable_accuracy_is_explicit(self):
        lock = choose_validation({"cheap": [.5, 300], "best": [.7, 500]}, .8, [400])
        self.assertEqual(lock["primary"], "best")
        self.assertFalse(lock["target_met"])

    def test_repeats_remain_one_question_and_failures_are_wrong(self):
        bank = [dict(id="A"), dict(id="B")]
        repeats = [[dict(id=q["id"], repeat=j, completed=not (q["id"] == "B" and j == 1),
                         final_text="42" if j == 0 or q["id"] == "B" else "9",
                         cost={"full_generated_tokens": 100 + j * 100}) for q in bank] for j in range(2)]
        result = values_for_repeats(repeats, bank, {"A": "42", "B": "42"})
        np.testing.assert_array_equal(result, [[.5, 150], [.5, 150]])
        repeats[1][0]["repeat"] = 0
        with self.assertRaisesRegex(ValueError, "repeated"):
            values_for_repeats(repeats, bank, {"A": "42", "B": "42"})

    def test_seal_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            seal(path, {"before": True})
            with self.assertRaises(FileExistsError):
                seal(path, {"before": False})
            self.assertEqual(json.loads(path.read_text()), {"before": True})

    def test_incomplete_fixture_and_retroactive_seals_rejected(self):
        # Intentionally stops before opening any answer files or labels.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            path.mkdir()
            setting = dict(cap=384, threshold=.95, mode="matched")
            before = dict(setting=setting, repeat=0, registration_sha256=digest(REGISTRATION), ids=["A"],
                          validation_lock_sha256="locked", validation_lock_epoch=10, sealed_epoch=20)
            manifest = dict(status="complete", fixture_only=False, upstream=verified_source(), repeat=0,
                            started_epoch=19, finished_epoch=30, **setting)
            path.with_suffix(".seal.json").write_text(json.dumps(before))
            for changes, message in [({"status": "interrupted"}, "incomplete"),
                                     ({"fixture_only": True}, "fixture"), ({}, "before sealing")]:
                altered = copy.deepcopy(manifest)
                altered.update(changes)
                (path / "manifest.json").write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, message):
                    audit_case(path, [dict(id="A", question="unit fixture")], setting, 0, "locked")


if __name__ == "__main__":
    unittest.main()
