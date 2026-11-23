"""Recheck the blinded grader on the previously revealed independent run."""

import json
from pathlib import Path
import sys

import numpy as np

from audit_fusion_holdout import reconcile
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from stochastic_voc.mmlupro_numeric_control_online import parent
import portable_voc


def run(root):
    old = root/"mmlupro-prompt-batch-independent-fresh"
    registration = old/"REGISTRATION.json"
    seal = portable_voc.hash_file(registration)
    plan = old/"PANEL_PLAN.json"
    source_plan = read(plan)
    assert portable_voc.hash_file(plan) == read(registration)["panel_plan_sha256"]
    receipt_file = old/"ACQUISITION.json"
    receipt = read(receipt_file)
    verified = old/"INDEPENDENT_VERIFIED.json"
    before = read(verified)
    assert before["acquisition_sha256"] == portable_voc.hash_file(receipt_file)
    assert seal == before["registration"] == receipt["registration"]
    previous_cost = old/"INDEPENDENT_COST_REPORT.json"
    cost = read(previous_cost)
    assert cost["verified_sha256"] == portable_voc.hash_file(verified)
    checks = {}
    for name, panel in source_plan["panels"].items():
        roster = old/panel["cohort"]
        assert portable_voc.hash_file(roster) == panel["cohort_sha256"]
        rows = list(map(json.loads,roster.read_text().splitlines()))
        report = reconcile(dict(panel,seeds=source_plan["seeds"]),rows,old/"batches"/name,
                           receipt["batches"][name],seal,parent.regrade)
        original = before["panels"][name]
        for field in ("regraded_outputs","questions","checked_batches","pass_both_seeds"):
            assert report[field] == original[field]
        for seed in source_plan["seeds"]:
            baseline = original["by_seed"][str(seed)]
            observed = report["by_seed"][seed]
            assert observed["arms"] == baseline["arms"] and observed["paired_outcomes"] == baseline["paired_outcomes"]
            assert observed["passes"] == baseline["passes"]
            historical = cost["panels"][name]["by_seed"][str(seed)]["joint_paired95"]
            assert all(np.allclose(observed["joint_paired95"][k],v,rtol=1.e-12,atol=1.e-12)
                       for k,v in historical.items())
        checks[name] = dict(questions=len(rows), regraded_outputs=report["regraded_outputs"],
                            all_point_and_interval_values_reproduced=True)
    output = root/"mmlu-blind-fusion-holdout-protocol"
    assert sum(row["regraded_outputs"] for row in checks.values()) == 1624
    atomic(output/"HISTORICAL_GRADER_CHECK.json",dict(panels=checks,
        audited_previous_outputs=1624, model_run=False, prospective_panels_used=False,
        previous_reference_sha256=portable_voc.hash_file(verified),
        previous_cost_sha256=portable_voc.hash_file(previous_cost),
        grader_sha256=portable_voc.hash_file(Path(reconcile.__code__.co_filename)),
        scope="Replay already revealed paired historical outputs through the local-only grader. "
              "This verifies accounting and statistical reporting and makes no claim about the reserved holdout."))
    print(json.dumps(checks))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
