"""Measure a direct arithmetic-expression action with exact operand and option checks."""

from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc

CAP=48
PROMPT=(
    "Write a single arithmetic expression that evaluates to the requested quantity. "
    "Use only numbers in the problem, parentheses, and +, -, *, /. Use 100 for percents. "
    "Give the calculation itself without prose and without an equality.\n\n"
    "Problem: An item priced at 120 dollars is discounted by 15 percent. What is the new price?\n"
    "Expression: 120*(1-15/100)\n\n"
    "Problem: Four equal bags contain a total of 36 ounces. How many ounces are in each bag?\n"
    "Expression: 36/4\n\nProblem: "
)
FIRST_LINE=re.compile(r"^\s*(?:expression\s*:\s*)?([0-9.()+*/\t -]{3,120})\s*(?:\n|=|$)",re.I)


def stem(question):
    return question.rsplit(" Answer choices are ",1)[0]


def operands_given(question):
    from stochastic_voc.verify_trace_arithmetic import proven_values
    from stochastic_voc.verify_dependency_arithmetic import cleaned_math

    return proven_values(cleaned_math(stem(question)),"")


def checked(question,text):
    from stochastic_voc.verify_grounded_answer import grounded_value
    from voc_baseline.grading import numeric_value
    from voc_controller.state import normalize_math

    match=FIRST_LINE.match(normalize_math(text).lstrip())
    if not match:
        return None
    expression=match[1].strip()
    try:
        result=grounded_value(expression,operands_given(question)|{Fraction(1),Fraction(100)})
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        return None
    if result not in {numeric_value(x) for x in options(question)}:
        return None
    return {"expression":expression,"value":str(result)}


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read
    from voc_baseline.inference import derived_seed

    old=root/"mmlupro-477-route-confirmation"
    short=root/"mmlupro-477-full-batch-development"
    dev=root/"mmlupro-budget-split-development"
    out=root/"mmlupro-direct-expression-development"
    out.mkdir(exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    control=read(old/"AUDIT.json")
    current=read(short/"AUDIT.json")
    blocks=sorted(read(dev/"AUDIT.json")["batches"])
    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    manifest=out/"manifest.json"
    design={
        "frozen_inputs":lock,"code_sha256":portable_voc.hash_file(Path(__file__)),
        "files":blocks,"cap":CAP,"temperature":0.,
        "hypothesis":"A short executable calculation, elicited directly without a paid native prefix, can take over easy arithmetic cases under an exact option check.",
        "choice_rule":"Try only when at least two distinct literals appear in the question body. Accept a nontrivial exact calculation over the registered literals if the result is listed among the author options. Charge all attempts. Otherwise use the previously paid v60 short path and its readout.",
        "scope":"Same 128 already exposed MMLU-Pro development questions, with paired controls and both seeds. Timing measures only the new calls.",
    }
    if manifest.exists():
        assert read(manifest)["protocol"]==design
    receipt=dict(protocol=design,status="running",states=0,target=256,errors=0,started=utc())
    atomic(manifest,receipt)
    backend,_,bank=v60.gate.backend_for(REG,plan)
    sampling=replace(backend.sampling,temperature=0.)
    totals={s:Counter() for s in SEEDS}
    hashes={}
    try:
        for name in blocks:
            a,b=old/"batches"/name,short/"batches"/name
            assert portable_voc.hash_file(a)==control["verified_batches"][name]
            assert portable_voc.hash_file(b)==current["batch_hashes"][name]
            baseline,fast=read(a),read(b)
            ids,seed=baseline["ids"],baseline["seed"]
            assert (fast["ids"],fast["seed"])==(ids,seed)
            output=out/"batches"/name
            if not output.exists():
                queued,requests=[],[]
                for q in ids:
                    p=bank[q]
                    if len(operands_given(p.question))<2:
                        continue
                    prompt=backend.prepare_control(PROMPT+stem(p.question)) + backend.encode("Expression: ")
                    requests.append((prompt,CAP,derived_seed(seed,q,"direct-exact-expression"),False,sampling))
                    queued.append(q)
                started=perf_counter()
                additional=backend.generate_many(requests) if queued else []
                elapsed=perf_counter()-started
                proposals={}
                for q,call,attempt in zip(queued,requests,additional,strict=True):
                    p=bank[q]
                    result=checked(p.question,attempt.text)
                    correct=v60.short.score(p,r"\boxed{"+result["value"]+"}") if result else None
                    proposals[q]=dict(proof=result,correct=correct,generation=asdict(attempt),
                                      submitted=len(call[0]),tokens=len(attempt.token_ids))
                atomic(output,dict(ids=ids,seed=seed,proposals=proposals,wall=elapsed))
            measured=read(output)
            assert (measured["ids"],measured["seed"])==(ids,seed)
            hashes[name]=portable_voc.hash_file(output)
            for q,a,b in zip(ids,baseline["arms"]["original70"]["rows"],fast["rows"],strict=True):
                assert (a["problem_id"],b["problem_id"])==(q,q)
                proposed=measured["proposals"].get(q)
                supports=bool(proposed and proposed["proof"])
                values=dict(questions=1,baseline_correct=int(a["correct"]),baseline_generated=a["output_tokens"],
                           short_correct=int(b["correct"]),short_generated=b["output_tokens"],
                           attempted=int(proposed is not None),accepted=int(supports),
                           accepted_correct=int(supports and proposed["correct"]),
                           correct=int(proposed["correct"]) if supports else int(b["correct"]),
                           generated=(proposed["tokens"] if proposed else 0)+(0 if supports else b["output_tokens"]),
                           added_inputs=proposed["submitted"] if proposed else 0)
                totals[seed].update(values)
            receipt["states"]+=len(ids)
            atomic(manifest,receipt)
            print(json.dumps({"states":receipt["states"],"target":receipt["target"]}),flush=True)
        assert receipt["states"]==256
        receipt["status"]="complete"
    except BaseException as error:
        receipt.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt["updated"]=utc()
        atomic(manifest,receipt)
    metrics={}
    for seed,x in totals.items():
        metrics[seed]=dict(raw=x,accuracy_delta_pp=100*(x["correct"]-x["baseline_correct"])/x["questions"],
                           short_path_accuracy_change_pp=100*(x["correct"]-x["short_correct"])/x["questions"],
                           generated_saving_pct=100*(1-x["generated"]/x["baseline_generated"]))
    atomic(out/"AUDIT.json",dict(by_seed=metrics,batch_hashes=hashes,scope=design["scope"]))
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

