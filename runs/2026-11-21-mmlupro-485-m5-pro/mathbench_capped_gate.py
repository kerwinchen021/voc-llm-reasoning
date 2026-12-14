"""Cross-fit abstaining readout rules with an explicit arithmetic check."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_capped_choice_readout import CAPS, BASELINE
from mathbench_v60_confirmation import REG, SEEDS
from stochastic_voc.verify_trace_arithmetic import operands, proven_values
from voc_controller.state import verification


RULES = ("margin","arithmetic","agreement")
THRESHOLDS = (0.,.1,.25,.5,.75,1.,1.5,2.)


def verified_value(problem, text):
    result = verification(text)
    if not result or not result["valid"]:
        return None
    stem = problem.split(" Answer choices are ",1)[0]
    left,right = result["claim"].split(" = ",1)
    known = proven_values(stem,text)
    needed = operands(left)
    if not needed or not needed <= known or left == right:
        return None
    if len(needed)<2 and not any(c in left for c in ("*","/","+")):
        return None
    return Fraction(result["computed_left"])


def pairs(root):
    tokenizer=Tokenizer.from_file("work/p12-qwen-fp16/tokenizer.json")
    cohort={row["id"]:row for row in map(json.loads,REG.with_name("cohort257.jsonl").read_text().splitlines())}
    dev=root/"mathbench-capped-readout-development"
    controls=root/"mathbench-v60-confirmation"
    result=[]
    for file in sorted((dev/"batches").glob("*.json")):
        data=json.loads(file.read_text())
        raw=json.loads((controls/"batches"/file.name).read_text())
        for row,source in zip(data["rows"],raw["arms"]["v60"]["rows"],strict=True):
            question=cohort[row["id"]]["question"]
            assert (row["id"], row["seed"])==(source["id"],source["seed"])
            previous=None
            for cap in CAPS:
                candidate=row["variants"].get(f"{cap}|as_shown")
                if not candidate:
                    continue
                answer=source["answer"]["token_ids"][:cap]
                visible=tokenizer.decode(answer,skip_special_tokens=True)
                try:
                    evidence=verified_value(question,visible)
                except (ValueError,SyntaxError,OverflowError,ZeroDivisionError):
                    evidence=None
                target=Fraction(candidate["value"])
                candidate["has_agreeing_equality"]=evidence==target
                candidate["agrees_with_prior_readout"]=previous==target
                previous=target
            result.append(row)
    assert len({(row["id"],row["seed"]) for row in result})==514
    return result


def choose(row, cap, method, threshold):
    """Apply a rule using the selected checkpoint and, for agreement, one prior readout."""
    spec=row["variants"].get(f"{cap}|as_shown")
    fallback=row[BASELINE]
    if not spec or not np.isfinite(threshold):
        return fallback,0,False
    extra=spec["readout_submitted"]
    if method=="agreement":
        index=CAPS.index(cap)
        prior=row["variants"].get(f"{CAPS[index-1]}|as_shown")
        extra += prior["readout_submitted"] if prior else 0
    test=(method=="margin" or (method=="arithmetic" and spec["has_agreeing_equality"])
          or (method=="agreement" and spec["agrees_with_prior_readout"]))
    use=test and spec["margin"]>=threshold
    return ((spec["correct"],spec["generated"]) if use else fallback),extra,use


def measures(rows, rule):
    out={}
    for seed in SEEDS:
        n=hits=gen=prior_hits=prior_gen=checks=decisions=0
        for row in rows:
            if row["seed"]!=seed:
                continue
            pair, cost, cut = rule(row)
            n+=1
            hits+=int(pair[0])
            gen+=pair[1]
            prior_hits+=int(row["original"][0])
            prior_gen+=row["original"][1]
            checks+=cost
            decisions+=cut
        out[seed]={
            "questions":n,"correct":hits,"original_correct":prior_hits,
            "accuracy_delta_pp":100*(hits-prior_hits)/n,
            "generated_saving_pct":100*(1-gen/prior_gen),
            "readout_input_upper_charge":checks,"early_decisions":decisions,
        }
    return out


def run(root):
    values=pairs(root)
    grid=[(cap,method,threshold) for cap in CAPS for method in RULES
          for threshold in THRESHOLDS if cap!=CAPS[0] or method!="agreement"]
    grid.append((CAPS[-1],"margin",float("inf")))

    def folds(r):
        return int(sha256(r["id"].encode()).hexdigest()[:8],16)%5

    selected={}
    settings={}
    for f in range(5):
        training=[row for row in values if folds(row)!=f]
        options=[]
        for args in grid:
            metrics=measures(training,lambda row:choose(row,*args))
            minimum_saving=min(item["generated_saving_pct"] for item in metrics.values())
            if minimum_saving>=50:
                minimum_acc=min(item["accuracy_delta_pp"] for item in metrics.values())
                # Rely primarily on both-seed accuracy. Prefer a lower input overhead on ties.
                options.append((minimum_acc,-mean(item["readout_input_upper_charge"] for item in metrics.values()),minimum_saving,args))
        args=max(options)[-1]
        settings[f]=[*args[:2],args[2] if np.isfinite(args[2]) else "disabled"]
        for row in values:
            if folds(row)==f:
                selected[row["id"],row["seed"]]=choose(row,*args)
    report={
        "evidence":"Physically scored prefixes from completed MathBench v60 traces. A holdout decision uses the prefix, displayed options and fitted threshold. Both seed observations for each question stay in one fold.",
        "conditional_scope":"Remainder of v60 uses exactly the already measured continuations in replay. Input charge shown conservatively includes the full scored prefixes on cases where the early rule was checked, before deducting replaced late input. Time requires an online rerun.",
        "fold_settings":settings,
        "nested":measures(values,lambda row:selected[row["id"],row["seed"]]),
        "descriptive":{str(args):measures(values,lambda row:choose(row,*args)) for args in grid},
    }
    target=root/"mathbench-capped-readout-development"/"SELECTIVE_READOUT_DEVELOPMENT.json"
    target.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="descriptive"},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

