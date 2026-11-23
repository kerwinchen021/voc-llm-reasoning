"""Test forecast-budgeted independent corrections after the fixed continuation gate."""

import json
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-budget-allocation-development"
ALLOWANCES = (None,4.,8.,12.,16.,24.,32.,48.)


def run(root):
    start = perf_counter()
    folder,sources,batches,keys,labels,arrays,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,*base = arrays
    cohort = REG.with_name("cohort477.jsonl")
    augmented,_ = add_categories(design,keys,cohort)
    capped,_ = add_categories(raw,keys,cohort)
    predictor = separate_risks(ledger[:,0,0],True)
    baseline_path = folder/"AUDIT.json"
    baseline = read(baseline_path)["with_conditional_risk_at_both_stages"]
    arguments = dict(restart_panel=(augmented,ledger,allowed),
        restart_predictor=predictor,restart_penalties=PENALTIES,
        continuation_predictor=predictor,continuation_penalties=PENALTIES,
        actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    result = evaluate(design,capped,ledger,allowed,*base,None,**arguments,restart_allowances=ALLOWANCES)
    matched = json.loads(json.dumps(result["continuation_only"]))
    assert matched == baseline["continuation_only"]
    assert all(item["continuation"] == baseline["folds"][str(k)]["continuation"] for k,item in result["folds"].items())
    sources[str(baseline_path.relative_to(root))] = portable_voc.hash_file(baseline_path)
    output = root/NAME
    output.mkdir(exist_ok=True)
    receipt = dict(states=len(keys),batches=batches,sources=sources,seconds=perf_counter()-start,
        runner_sha256=portable_voc.hash_file(Path(__file__)),allowance_grid=ALLOWANCES,
        control=baseline,allocated=result,
        scope="Exposed development only. Hold both seeds of each question out together. The capped "
        "continuation gate reproduces the previous rule. For uncapped questions allocate a training-calibrated "
        "predicted generation allowance per eligible state. Within each held group and seed, consider positive "
        "predicted improvements in descending expected gain per forecast token, permitting at most one retry per "
        "question. Both seeds share the same parameters. Measured outcome costs score the policy, never allocate "
        "the held-out budget. No independent-validation result or newly measured adaptive timing.")
    p = output/"AUDIT.next"
    p.write_text(json.dumps(receipt,indent=2)+"\n")
    p.replace(output/"AUDIT.json")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
