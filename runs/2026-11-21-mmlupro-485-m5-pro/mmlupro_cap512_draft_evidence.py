"""Use number consistency and checked equations already visible at the answer cap."""

from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_pooled_risk import NAME as POOLED, continuation_risks
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_draft_action_audit import NUMBER
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import numeric_value
from voc_controller.state import verification
import portable_voc


NAME = "mmlupro-cap512-draft-evidence-development"
WIDTH = 9


def evidence(question, answer):
    text = answer["text"]
    exact = set(map(numeric_value,options(question)))
    matches = []
    for number in NUMBER.finditer(text):
        try:
            value = numeric_value(number.group())
        except ValueError:
            continue
        if value in exact:
            matches.append((number.end(),value))
    counts = Counter(value for _,value in matches)
    last = matches[-1][1] if matches else None
    window = {value for offset,value in matches if len(text)-offset < 160}
    claims = [claim for line in text.splitlines() if (claim := verification(line))]
    checked = {numeric_value(claim["computed_left"]) for claim in claims if claim["valid"]}
    return [len(claims),sum(bool(claim["valid"]) for claim in claims),len(checked & exact),
            bool(claims and claims[-1]["valid"]),len(window),max(counts.values(),default=0),
            counts.get(last,0),last in checked,
            len(text)-matches[-1][0] if matches else len(text)]


def run(root):
    clock = perf_counter()
    _,sources,batches,keys,labels,values,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,original,folds,seeds = values
    cohort = REG.with_name("cohort477.jsonl")
    items = {row["id"]:row for row in map(json.loads,cohort.read_text().splitlines())}
    early,_ = add_categories(raw,keys,cohort)
    late,_ = add_categories(design,keys,cohort)
    columns = np.zeros((len(keys),WIDTH))
    index = {key:i for i,key in enumerate(keys)}
    panel = root/FRONTIER
    sweep = read(panel/"AUDIT.json")
    used = []
    for name,digest in sweep["batches"].items():
        file = panel/"batches"/name
        assert portable_voc.hash_file(file) == digest
        arm = read(file)
        for row in arm["arms"]["512"]["rows"]:
            key = (row["id"],arm["seed"])
            i = index[key]
            before = row["answer"]
            if (before or {}).get("finish_reason") == "length":
                columns[i] = evidence(items[key[0]]["question"],before)
                used.append(i)
    assert sorted(used) == list(np.flatnonzero(allowed[:,1])) and len(used) == 151
    predictor = separate_risks(ledger[:,0,0],True)
    result = evaluate(design,np.c_[early,columns],ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
        restart_panel=(late,ledger,allowed),restart_predictor=predictor,restart_penalties=PENALTIES,
        actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    old = root/POOLED/"AUDIT.json"
    sources[str(old.relative_to(root))] = portable_voc.hash_file(old)
    output = root/NAME
    output.mkdir(exist_ok=True)
    staged = output/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),capped=len(used),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-clock,
        reference=read(old)["pooled"],result=result,scope="Development held-batch replay. Add exact offered "
        "values and arithmetic consistency from the raw capped draft, before any recovery. Pooled "
        "continuation model, action menu and uncapped feature schema retained. No new model requests."),
        indent=2)+"\n")
    staged.replace(output/"AUDIT.json")
    print(json.dumps({stage:{s:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                             for s,row in report.items()} for stage,report in result.items() if stage!="folds"},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
