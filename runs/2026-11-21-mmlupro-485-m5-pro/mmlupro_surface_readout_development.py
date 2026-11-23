"""Check whether auditable conclusions already written by the short path rescue choices."""

from hashlib import sha256
from pathlib import Path
import json
import re
import sys

from mathbench_capped_gate import verified_value
from mmlupro_route_confirmation import REG, SEEDS, options
from voc_baseline.grading import numeric_value, grade_answer


SCALAR = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:(?:\s*/\s*[+-]?\d+)|(?:[eE][+-]?\d+))?"
TERMINAL = re.compile(
    r"(?im)(?:final\s+(?:numerical\s+)?answer\s*(?:is|:)|"
    r"(?:therefore|thus|hence)[^\n.!?]{0,90}?\b(?:answer|result)\s*(?:is|:))"
    r"\s*[*$\s]*(" + SCALAR + r")(?![0-9/])"
)
RULES=("explicit_conclusion","grounded_equality","conclusion_or_equality","agreeing_conclusion_and_equality","keep")


def proposals(problem, rationale):
    values={numeric_value(option) for option in options(problem)}
    tail=rationale[-500:]
    final=None
    for m in TERMINAL.finditer(tail):
        try:
            value=numeric_value(m[1])
        except ValueError:
            continue
        if value in values:
            final=value
    try:
        witness=verified_value(problem,rationale)
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        witness=None
    if witness not in values:
        witness=None
    return final,witness


def selected(rule, final, witness):
    if rule=="explicit_conclusion":
        return final
    if rule=="grounded_equality":
        return witness
    if rule=="conclusion_or_equality":
        return final if final is not None else witness
    if rule=="agreeing_conclusion_and_equality" and final==witness:
        return final
    return None


def run(root):
    source=root/"mmlupro-477-full-batch-development"
    baseline=root/"mmlupro-477-route-confirmation"
    proof=json.loads((source/"AUDIT.json").read_text())
    comparisons=json.loads((baseline/"AUDIT.json").read_text())
    questions = {r["id"]:r for r in map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines())}
    records=[]
    for name,expected in proof["batch_hashes"].items():
        b=source/"batches"/name
        assert sha256(b.read_bytes()).hexdigest()==expected
        block=json.loads(b.read_text())
        for row in block["rows"]:
            item=questions[row["id"]]
            text=(row.get("answer") or {}).get("text","")
            explicit,checked=proposals(item["question"],text)
            considered={}
            for rule in RULES:
                prediction=selected(rule,explicit,checked)
                considered[rule]=int(row["correct"]) if prediction is None else int(
                    grade_answer(r"\boxed{"+str(prediction)+"}",item["answer"],item["grader"]).correct)
            records.append(dict(id=row["id"],seed=row["seed"],originally_correct=int(row["correct"]),
                                proposed=considered,explicit=explicit is not None,witness=checked is not None))
    assert len({(r["id"],r["seed"]) for r in records})==len(records)==954

    def scores(block, strategy):
        stats={}
        for s in SEEDS:
            a=[r for r in block if r["seed"]==s]
            change=sum(r["proposed"][strategy(r)]-r["originally_correct"] for r in a)
            correct=sum(r["proposed"][strategy(r)] for r in a)
            stats[s]=dict(n=len(a),correct=correct,net_change=change,change_pp=100*change/len(a),
                          explicit_conclusions=sum(r["explicit"] for r in a),verified_equalities=sum(r["witness"] for r in a))
        return stats

    def fold(r):
        return int(sha256(r["id"].encode()).hexdigest()[:8],16)%5

    chosen={}
    for f in range(5):
        training=[r for r in records if fold(r)!=f]
        choices=[(min(m["change_pp"] for m in scores(training,lambda r:rule).values()),
                  rule=="keep",rule) for rule in RULES]
        chosen[f]=max(choices)[-1]
    check=scores(records,lambda r:chosen[fold(r)])
    for s,v in check.items():
        old=comparisons["by_seed"][str(s)]["original70"]["correct"]
        v["delta_pp_vs_original70"]=100*(v["correct"]-old)/v["n"]
    audit={
        "scope":"Development-only exact regrading of previously measured short-path traces. No new generated tokens. The two seeds for a question stay in the same fold.",
        "nested":check,"selected_folds":chosen,
        "descriptive":{rule:scores(records,lambda r:rule) for rule in RULES},
    }
    (source/"SURFACE_READOUT_DEVELOPMENT.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

