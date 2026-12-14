"""Verify anonymous predictions can reproduce the scores and charges of labeled physical runs."""
import json
from pathlib import Path
import sys

from direct_box_blind_receipts import prediction_only,regrade_batch
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
from voc_baseline.data import Problem
import portable_voc


def run(folder,roster,output):
    from stochastic_voc.mmlupro_numeric_control_online import parent
    manifest_file=folder/"manifest.json";manifest=read(manifest_file);assert manifest["status"]=="complete"
    subjects={r["id"]:Problem(r["id"],r["question"],r["answer"],r["grader"]) for r in map(json.loads,roster.read_text().splitlines())}
    checked=recovery=0
    for name,digest in manifest["receipts"].items():
        block=checked_receipt(folder/"batches"/name,digest)
        arms={"candidate":block["arms"]["direct_box_fallback"],"original70":block["arms"]["original70"]}
        stripped=prediction_only(arms)
        assert '"correct":' not in json.dumps(stripped)
        score=regrade_batch(stripped,block["ids"],block["seed"],subjects,parent.regrade)
        for a,b in ((score["original70"],arms["original70"]),(score["candidate"],arms["candidate"]),
                    (score["candidate"]["base"],arms["candidate"]["base"]),(score["candidate"]["fallback"],arms["candidate"]["fallback"])):
            if a is None:assert b is None;continue
            assert [row["correct"] for row in a["rows"]]==[row["correct"] for row in b["rows"]]
            assert [a[k] for k in ("generated","submitted","seconds")]==[b[k] for k in ("generated","submitted","seconds")]
        checked+=2*len(block["ids"])
        recovery+=sum(row["original_fallback"] for row in arms["candidate"]["rows"])
    atomic(output,dict(device=manifest["binding"]["device"],paired_arm_outputs=checked,
        actual_fallbacks=recovery,manifest_sha256=portable_voc.hash_file(manifest_file),
        runner_sha256=portable_voc.hash_file(Path(__file__)),grader_file_sha256=portable_voc.hash_file(Path(regrade_batch.__code__.co_filename)),
        scope="Remove correctness fields from existing physical receipts and regrade against the source roster. All final answers, baseline/fallback scores and token costs reconciled. No new generation, no independent questions accessed."))
    print(checked,recovery)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
