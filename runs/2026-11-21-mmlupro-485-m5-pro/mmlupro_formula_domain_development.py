"""Measure two inexpensive exact-arithmetic drafts on the complete exposed MMLU-Pro panel."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import metrics
from mmlupro_direct_expression_development import CAP, PROMPT, checked, operands_given, stem
from mmlupro_full_group_gate import physical_pairs
from mmlupro_route_confirmation import REG, SEEDS
import portable_voc


PLAN = (
    "Compute the requested quantity. Write one short sentence stating the relation, "
    "then an Expression line with a single arithmetic expression. Use the stated numbers, "
    "parentheses, +, -, *, and /. Use 100 for percent conversions.\n\n"
    "Problem: A store buys a packet for 40 dollars and increases its price by 25 percent. "
    "What is the selling price?\nPlan: Multiply cost by one plus the markup rate.\n"
    "Expression: 40*(1+25/100)\n\n"
    "Problem: A team travels 42 miles in 3 hours. What is the average speed?\n"
    "Plan: Divide distance by time.\nExpression: 42/3\n\nProblem: "
)
EXPRESSION_LINE=re.compile(r"(?im)^\s*Expression\s*:\s*([^\n]{1,120})")
METHODS=("direct","short_plan")


def proposal_requests(backend,bank,ids,seed):
    from voc_baseline.inference import derived_seed

    calls, labels = [], []
    for q in ids:
        row=bank[q]
        if len(operands_given(row.question))<2:
            continue
        prompt=stem(row.question)
        for method,instruction,header,cap in (
            ("direct",PROMPT,"Expression: ",CAP),("short_plan",PLAN,"Plan: ",64)
        ):
            given=backend.prepare_control(instruction+prompt)+backend.encode(header)
            sampling=replace(backend.sampling,temperature=0.)
            calls.append((given,cap,derived_seed(seed,q,"formula-domain-"+method),False,sampling))
            labels.append((q,method))
    return calls,labels


def assess(source,parts,out,expected):
    from voc_baseline.grading import grade_answer

    records,hits,counts=physical_pairs(source,parts)
    index={q["id"]:i for i,q in enumerate(records)}
    candidates={}
    passed=0
    digests={}
    for file in sorted((out/"batches").glob("*.json")):
        data=json.loads(file.read_text())
        assert data["source_batch"]==expected[file.name]
        for q in data["ids"]:
            key=q,data["seed"]
            assert key not in candidates
            candidates[key]=data["drafts"].get(q,{})
        digests[file.name]=portable_voc.hash_file(file)
        passed+=len(data["ids"])
    assert passed==len(candidates)==954

    def play(rule,min_complexity,selected):
        altered=hits.copy()
        spent=counts.copy()
        coverage={s:[0,0] for s in SEEDS}
        for q in records:
            i=index[q["id"]]
            if not selected[i]:
                continue
            for j,seed in enumerate(SEEDS):
                row=candidates[q["id"],seed]
                if not row:
                    continue
                first=row["direct"] if rule!="short_plan" else row["short_plan"]
                second=row["short_plan"] if rule=="agreement" else None
                p=first["proof"]
                additional=first["generated"]+(second["generated"] if second else 0)
                if second and (not second["proof"] or not p or p["value"]!=second["proof"]["value"]):
                    p=None
                eligible=p is not None and p["operators"]>=min_complexity
                if eligible:
                    grade=grade_answer(r"\boxed{"+p["value"]+"}",q["answer"],q["grader"])
                    altered[i,j,1]=grade.correct
                    spent[i,j,1]=additional
                    coverage[seed][0]+=1
                    coverage[seed][1]+=int(grade.correct)
                else:
                    spent[i,j,1]+=additional
        report=metrics(np.zeros((selected.sum(),len(SEEDS)),dtype=bool),altered[selected],spent[selected],SEEDS,False)
        report["coverage_correct"]=coverage
        return report,altered,spent

    n=len(records)
    folds=np.array([int(sha256(q["id"].encode()).hexdigest()[:8],16)%5 for q in records])
    recipes=[(r,c) for r in (*METHODS,"agreement") for c in (1,2,3)]
    selected={}
    followup_hit=hits.copy()
    followup_spend=counts.copy()
    details={}
    for rule, complexity in recipes:
        m,*_=play(rule,complexity,folds>=0)
        details[f"{rule}|{complexity}"]=m
    for f in range(5):
        train=folds!=f
        choices=[]
        plain=metrics(np.zeros((train.sum(),len(SEEDS)),dtype=bool),hits[train],counts[train],SEEDS,False)
        saving=min(plain["generated_saving_pct"].values())
        if saving>=50:
            choices.append((min(plain["delta_pp"].values()),saving,"use_short",0))
        for rule, complexity in recipes:
            m,*_=play(rule,complexity,train)
            saving=min(m["generated_saving_pct"].values())
            if saving>=50:
                choices.append((min(m["delta_pp"].values()),saving,rule,complexity))
        if not choices:
            selected[f]=["use_short",0]
            continue
        _,_,rule,complexity=max(choices)
        selected[f]=[rule,complexity]
        if rule!="use_short":
            _,a,b=play(rule,complexity,~train)
            followup_hit[~train]=a[~train]
            followup_spend[~train]=b[~train]
    results={
        "scope":"Previously exposed MMLU-Pro. Each proposed expression is physically generated. Failed drafts are charged. Same-question outcomes for both seeds remain in one fold.",
        "nested":metrics(np.zeros((n,len(SEEDS)),dtype=bool),followup_hit,followup_spend,SEEDS,False),
        "selected_folds":selected,"descriptive":details,"batch_hashes":digests,
    }
    (out/"AUDIT.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps({k:v for k,v in results.items() if k not in ("batch_hashes","descriptive")},indent=2))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read

    source=root/"mmlupro-477-route-confirmation"
    current=root/"mmlupro-477-full-batch-development"
    out=root/"mmlupro-formula-domain-development"
    out.mkdir(exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    verified=read(source/"AUDIT.json")
    ref = current/"AUDIT.json"
    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    manifest=out/"manifest.json"
    frozen={"registration":lock,"source_audit_sha256":portable_voc.hash_file(source/"AUDIT.json"),
            "full_short_audit_sha256":portable_voc.hash_file(ref),"code_sha256":portable_voc.hash_file(Path(__file__)),
            "methods":METHODS,"scope":"Previously exposed cohort and labels. Programs are generated without options and admitted only if grounded in question literals and exactly equal to an original option."}
    if manifest.exists():
        assert read(manifest)["frozen"]==json.loads(json.dumps(frozen))
    backend,_,bank=v60.gate.backend_for(REG,plan)
    states=dict(frozen=frozen,status="running",states=0,target=954,errors=0,started=utc())
    atomic(manifest,states)
    try:
        for name,h in sorted(verified["verified_batches"].items()):
            path=source/"batches"/name
            assert portable_voc.hash_file(path)==h
            base=read(path)
            ids,seed=base["ids"],base["seed"]
            save=out/"batches"/name
            if not save.exists():
                requests,labels=proposal_requests(backend,bank,ids,seed)
                start=perf_counter()
                generated=backend.generate_many(requests) if requests else []
                wall=perf_counter()-start
                drafts={}
                for call,(q,method),result in zip(requests,labels,generated,strict=True):
                    expression=result.text
                    if method=="short_plan":
                        proof=EXPRESSION_LINE.search(expression)
                        expression=proof[1] if proof else ""
                    proof=checked(bank[q].question,expression)
                    if proof:
                        proof.update(operators=sum(proof["expression"].count(x) for x in "+-*/"))
                    drafts.setdefault(q,{})[method]=dict(proof=proof,generated=len(result.token_ids),
                                                         submitted=len(call[0]),completion=asdict(result))
                atomic(save,dict(ids=ids,seed=seed,drafts=drafts,wall=wall,source_batch=h))
            data=read(save)
            assert (data["ids"],data["seed"],data["source_batch"])==(ids,seed,h)
            states["states"]+=len(ids)
            atomic(manifest,states)
            print(json.dumps({"states":states["states"],"target":954}),flush=True)
        assert states["states"]==954
        states["status"]="complete"
    except BaseException as error:
        states.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        states["updated"]=utc()
        atomic(manifest,states)
    assess(source,current,out,verified["verified_batches"])


if __name__=="__main__":
    run(Path(sys.argv[1]))

