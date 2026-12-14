"""Invalid frozen decisions must never expose official answer columns."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import scripts.analyze_repeated_pilot as analysis
from scripts.repeated_pilot_design import sample_seed
from scripts.run_repeated_pilot import collect_actions, prefix_hash
from tests.test_repeated_pilot import FakeBackend


class LabelBoundaryTests(unittest.TestCase):
    def test_invalid_seals_abort_before_reading_answer_column(self):
        # Synthetic records are confined to this temporary test directory.
        roles = ("train", "validation", "evaluation")
        rows = {}
        for index, role in enumerate(roles):
            row = dict(id=f"gsm8k:train:{index}", question=f"unit question {index}",
                       prompt_ids=[8], prefix_ids=[3], prefix_text="unit prefix",
                       prefix_finish="length", rollouts=[], outcomes_started_epoch=100)
            row["prefix_sha256"] = prefix_hash(row)
            row["prefix_seed"] = sample_seed(row["id"], -1, 128, "prefix")
            rows[role] = collect_actions(FakeBackend(), [row], 1, float("inf"), [])
        with TemporaryDirectory() as temp:
            source, bank = Path(temp) / "source", Path(temp) / "bank"
            source.mkdir()
            manifest = dict(status="complete", fixture_only=False,
                            registered_sha256="h", model_sha256="h",
                            validation_lock_sha256="h")
            for role in roles:
                for suffix in ("_sha256", "_hidden_sha256", "_seals_sha256"):
                    manifest[role + suffix] = "h"
            (source / "manifest.json").write_text(json.dumps(manifest))
            (source / "model.json").write_text(json.dumps({"training_ids": [rows["train"][0]["id"]]}))
            (source / "validation-lock.json").write_text("{}")

            def read_rows(path):
                role = Path(path).stem
                if role.endswith("-seals"):
                    return []
                if Path(path).parent == source:
                    return rows[role]
                return [{"id": r["id"], "question": r["question"]} for r in rows[role]]

            def question_columns_only(path, columns=None):
                self.assertEqual(columns, ["question"], "Official answers were exposed before audit")
                return SimpleNamespace(to_pylist=lambda: [{"question": f"unit question {i}"} for i in range(3)])

            with patch.object(analysis, "COUNTS", dict.fromkeys(roles, 1)), \
                 patch.object(analysis, "REPEATS", dict.fromkeys(roles, 1)), \
                 patch.object(analysis, "BANK", bank), \
                 patch.object(analysis, "validate_bank", return_value={"official_train_sha256": "h"}), \
                 patch.object(analysis, "digest", return_value="h"), \
                 patch.object(analysis, "read_jsonl", side_effect=read_rows), \
                 patch.object(analysis.np, "load", return_value=np.ones((1, 2))), \
                 patch.object(analysis, "decisions", return_value={"choices": {"fixed/384": [2]}}), \
                 patch.object(analysis, "audit_seals", side_effect=ValueError("invalid frozen decisions")) as seals, \
                 patch("pyarrow.parquet.read_table", side_effect=question_columns_only) as read_table:
                with self.assertRaisesRegex(ValueError, "invalid frozen decisions"):
                    analysis.analyze(source, Path(temp) / "analysis")
                seals.assert_called_once()
                read_table.assert_called_once()


if __name__ == "__main__":
    unittest.main()
