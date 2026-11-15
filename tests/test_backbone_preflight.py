import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_compare_study import digest
from scripts.backbone_runtime import profile_for, verify_snapshot
from scripts.run_backbone_preflight import verified_rows, write_rows
from scripts.run_repeated_pilot import prefix_hash


class BackbonePreflightTests(unittest.TestCase):
    def test_unregistered_models_fail_instead_of_falling_back(self):
        with self.assertRaisesRegex(ValueError, "uniquely registered"):
            profile_for("arbitrary/unregistered")

    def test_changed_metadata_is_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "config.json"
            path.write_text("original")
            profile = {"file_sha256": {"config.json": digest(path)}}
            verify_snapshot(profile, folder)
            path.write_text("modified")
            with self.assertRaisesRegex(ValueError, "Changed pinned metadata"):
                verify_snapshot(profile, folder)

    def test_file_and_exact_prefix_integrity_are_both_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            row = dict(id="train:1", prompt_ids=[1, 2], prefix_ids=[3, 4])
            row["prefix_sha256"] = prefix_hash(row)
            path = folder / "prefixes.jsonl"
            write_rows(path, [row])
            manifest = dict(prefixes_sha256=digest(path), training_ids=[row["id"]])
            self.assertEqual(verified_rows(folder, manifest), [row])
            row["prefix_ids"] = [3, 5]
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Changed preflight prefixes"):
                verified_rows(folder, manifest)
            manifest["prefixes_sha256"] = digest(path)
            with self.assertRaisesRegex(ValueError, "Changed exact prefix"):
                verified_rows(folder, manifest)

    def test_existing_raw_outputs_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.jsonl"
            write_rows(path, [{"original": True}])
            with self.assertRaises(FileExistsError):
                write_rows(path, [{"original": False}])
            self.assertEqual(json.loads(path.read_text()), {"original": True})


if __name__ == "__main__":
    unittest.main()
