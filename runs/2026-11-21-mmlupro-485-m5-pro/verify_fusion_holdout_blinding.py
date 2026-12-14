"""Verify that masking labels preserves physical decisions and charges on a used batch."""

import json
from pathlib import Path
import sys

from acquire_fusion_holdout import run_arms
from audit_fusion_holdout import grade_receipt
from freeze_mmlupro_blind_fusion_replication import NAME as DEVELOPMENT
from mathbench_choice_readout import load_score_module
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_fusion_holdout_protocol import NAME, prompts
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.data import Problem
import portable_voc


CLOCK = {"seconds","elapsed_s","prefix_s","inference_s","solver_s"}


def untimed(obj):
    if isinstance(obj,dict):
        return {key:untimed(value) for key,value in obj.items() if key not in CLOCK}
    if isinstance(obj,(list,tuple)):
        return list(map(untimed,obj))
    return obj

def difference_paths(left, right, path=""):
    if isinstance(left,dict) and isinstance(right,dict):
        for name in left.keys()|right.keys():
            yield from difference_paths(left.get(name),right.get(name),f"{path}/{name}")
    elif isinstance(left,list) and isinstance(right,list) and len(left)==len(right):
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            yield from difference_paths(a,b,f"{path}/{i}")
    elif left != right:
        yield path


def run(root, model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    development = root / DEVELOPMENT
    register = development/"REGISTRATION.json"
    rule = BlindFusion(read(register))
    roster = development/"cohort.jsonl"
    assert portable_voc.hash_file(roster) == read(register)["roster_sha256"]
    recorded = development/"metal"
    status = read(recorded/"manifest.json")
    assert status["binding"]["source_registration"] == portable_voc.hash_file(register)
    prior_file = recorded/"batches"/"000-103307.json"
    previous = checked_receipt(prior_file,status["receipts"][prior_file.name])
    seed = previous["seed"]
    roster_ = {row["id"]:row for row in prompts(roster)}
    rows = [roster_[key] for key in previous["ids"]]
    q,plan,_,weights,_ = inputs(root, model)
    backend, gpu_q, _ = v60.gate.backend_for(REG,plan)
    assert gpu_q.sha256 == q.sha256
    previous_dir = root/"mmlupro-prompt-batch-independent-fresh"
    seal = read(previous_dir/"REGISTRATION.json")
    scorer_path = previous_dir/seal["scorer"]
    assert portable_voc.hash_file(scorer_path) == seal["artifacts"][seal["scorer"]]
    scorer = load_score_module(scorer_path)
    order = ["candidate" if arm=="fusion112" else arm for arm in previous["order"] if arm!="native432"]
    blinded = run_arms(backend,q,v60,plan,scorer,rows,weights,rule,seed,order)
    subjects = {row["id"]:Problem(row["id"],row["question"],row["answer"],row["grader"])
                for row in map(json.loads,roster.read_text().splitlines())}
    assert all("correct" not in row for result in blinded.values() for row in result["rows"])
    graded = grade_receipt(dict(arms=blinded),subjects)["arms"]
    for arm, old_arm in (("original70","original70"),("candidate","fusion112")):
        actual, old = graded[arm],previous["arms"][old_arm]
        assert (actual["generated"],actual["submitted"]) == (old["generated"],old["submitted"])
        if arm=="original70":
            for row in actual["rows"]:
                parent.regrade(row,subjects[row["problem_id"]])
                # The raw placeholder grade was removed before transport.
                assert "correct" not in row["raw"]
            for row in old["rows"]:
                row["raw"].pop("correct",None)
        actual_rows = untimed(actual["rows"])
        old_rows = untimed(old["rows"])
        assert actual_rows == old_rows, (arm, list(difference_paths(actual_rows,old_rows)))

    result = dict(development_states=len(rows), outputs=len(rows)*len(order), seed=seed,
                  identical_non_timing_outputs_and_costs=True, heldout_inference=False,
                  receipt_sha256=portable_voc.hash_file(prior_file), candidate_sha256=portable_voc.hash_file(register),
                  worker_sha256=portable_voc.hash_file(Path(run_arms.__code__.co_filename)))
    atomic(root/NAME/"DEVELOPMENT_BLINDING_CHECK.json",result)
    print(json.dumps(result))


if __name__ == "__main__":
    run(*(Path(value).resolve() for value in sys.argv[1:]))
