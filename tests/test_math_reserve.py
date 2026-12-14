import unittest

from scripts.audit_math_source import question_hash
from scripts.prepare_math_reserve import eligible, materialize


class MathReserveTests(unittest.TestCase):
    def test_exposed_alias_blocks_entire_duplicate_group(self):
        rows = [{"problem": "Find  x"}, {"problem": "Find\nx"}, {"problem": "Find y"}]
        result = eligible(rows, set(), {"math:train:1"}, "train")
        assert [r["id"] for r in result] == ["math:train:2"]


    def test_content_exclusion_applies_across_source_ids(self):
        rows = [{"problem": "A repeated problem"}, {"problem": "A fresh problem"}]
        result = eligible(rows, {question_hash("A\n repeated problem")}, set(), "test")
        assert [r["id"] for r in result] == ["math:test:1"]


    def test_materialized_heldout_roles_never_contain_gold(self):
        sources = {"train": [{"problem": "Compute", "solution": r"\boxed{2}"}]}
        roster = [{"id": "math:train:0", "question_sha256": question_hash("Compute")}]
        assert materialize(roster, "train", sources) == [{"id": "math:train:0", "question": "Compute", "answer": "2"}]
        for role in ("validation", "evaluation"):
            assert materialize(roster, role, sources) == [{"id": "math:train:0", "question": "Compute"}]
