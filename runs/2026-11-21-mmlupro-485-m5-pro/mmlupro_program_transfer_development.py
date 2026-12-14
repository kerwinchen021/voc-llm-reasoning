"""Evaluate frozen MathQA programs with the displayed MMLU-Pro choice count."""


from collections import defaultdict
import json
from pathlib import Path
from string import ascii_uppercase
import sys

import numpy as np
import portable_voc

from mathbench_route_development import metrics
from mmlupro_full_group_gate import physical_pairs
from mmlupro_route_confirmation import REG, SEEDS, options
from voc_baseline.grading import numeric_value


def choice_adapter(question):
    values = options(question)
    assert 4<=len(values)<=10 and len({numeric_value(x) for x in values})==len(values)
    return dict(zip(ascii_uppercase[:len(values)],values,strict=True))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import mathqa_continuation_development as measured
    from stochastic_voc import mathqa_validation_extension_online as prior

    control=root/"mmlupro-477-route-confirmation"
    short=root/"mmlupro-477-full-batch-development"
    plan=portable_voc.verify_inputs(prior.REG,portable_voc.hash_file(prior.REG))
    cohort=REG.with_name("cohort477.jsonl")
    records,hits,cost=physical_pairs(control,short)
    existing=measured.numeric_choices
    try:
        measured.numeric_choices=choice_adapter
        planned=prior.programs(cohort,plan)
    finally:
        measured.numeric_choices=existing
    programs=planned["programs"]
    results=defaultdict(lambda:[0,0])
    combined_hits,combined_costs=hits.copy(),cost.copy()
    for i,row in enumerate(records):
        method,answer=programs[row["id"]]
        if method=="fallback":
            continue
        assert numeric_value(answer) in {numeric_value(x) for x in options(row["question"])}
        right=numeric_value(answer)==numeric_value(row["answer"])
        counters=results[method]
        counters[0]+=1
        counters[1]+=int(right)
        combined_hits[i,:,1]=right
        combined_costs[i,:,1]=0
    unchanged=np.zeros(hits.shape[:2],dtype=bool)
    summary={
        "scope":"Development on already evaluated MMLU-Pro questions. Frozen MathQA program index and thresholds; adapt only the number of scalar options. Unrouted questions use the paid short arm.",
        "coverage_and_correct_by_program":results,
        "with_short_path":metrics(unchanged,combined_hits,combined_costs,SEEDS,False),
        "selection_seconds":planned["selection_seconds"],
        "setup_seconds":planned["projection_index_seconds"],
    }
    path=short/"EXISTING_PROGRAM_ROUTE_DEVELOPMENT.json"
    path.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))



