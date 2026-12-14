import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.analyze_repeated_pilot import analyze, audit_seals
from scripts.run_repeated_pilot import hidden_hash


class RepeatedPilotAuditTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=f"q{i}",prefix_sha256=f"prefix{i}",outcomes_started_epoch=12.) for i in range(16)]
        self.hidden=np.arange(48,dtype=np.float32).reshape(16,3)
        self.manifest=dict(validation_lock_epoch=10.,model_sha256="model",validation_lock_sha256="lock")
        self.choices={"policy":[0,1]*8}
        self.seals=[]
        for offset in (0,8):
            batch=self.rows[offset:offset+8]
            self.seals.append(dict(offset=offset,role="evaluation",ids=[r["id"] for r in batch],
                                   sealed_epoch=11.,model_sha256="model",validation_lock_sha256="lock",
                                   prefix_sha256=[r["prefix_sha256"] for r in batch],
                                   hidden_sha256=hidden_hash(self.hidden[offset:offset+8]),
                                   decisions={"choices":{"policy":self.choices["policy"][offset:offset+8]}}))

    def check(self,seals=None,hidden=None):
        audit_seals(self.rows,self.hidden if hidden is None else hidden,
                    self.seals if seals is None else seals,self.manifest,self.choices)

    def test_all_question_batches_must_be_sealed_once(self):
        self.check()
        with self.assertRaisesRegex(ValueError,"duplicated"):
            self.check([self.seals[0],self.seals[0]])

    def test_post_outcome_decision_is_rejected(self):
        seals=copy.deepcopy(self.seals);seals[1]["sealed_epoch"]=13.
        with self.assertRaisesRegex(ValueError,"before outcomes"):
            self.check(seals)

    def test_modified_features_or_decisions_are_rejected(self):
        hidden=self.hidden.copy();hidden[8,0]+=1
        with self.assertRaisesRegex(ValueError,"representations"):
            self.check(hidden=hidden)
        seals=copy.deepcopy(self.seals);seals[0]["decisions"]["choices"]["policy"][0]=2
        with self.assertRaisesRegex(ValueError,"changed decision"):
            self.check(seals)

    def test_fixture_or_incomplete_run_cannot_open_evaluation_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for status,fixture in (("complete",True),("interrupted",False)):
                (root/"manifest.json").write_text(json.dumps(dict(status=status,fixture_only=fixture)))
                with patch("scripts.analyze_repeated_pilot.validate_bank",return_value={}),patch("pyarrow.parquet.read_table") as read:
                    with self.assertRaisesRegex(ValueError,"incomplete or fixture"):
                        analyze(root,root/"report")
                    read.assert_not_called()


if __name__=="__main__":unittest.main()
