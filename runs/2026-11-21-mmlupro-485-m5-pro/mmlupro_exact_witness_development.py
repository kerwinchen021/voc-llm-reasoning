"""Check exact short-expression coverage before asking a model to select a witness."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mathbench_transfer_fit import features
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_exact_correction import roots
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import grade_answer, numeric_value


STRUCTURAL={Fraction(1),Fraction(2),Fraction(100)}


def operations(a,b):
    yield a+b
    yield a-b
    yield b-a
    yield a*b
    if a:
        yield b/a
    if b:
        yield a/b


def covered_choices(question):
    stated=roots(question)
    given=sorted(stated|STRUCTURAL)
    targets={numeric_value(v):v for v in options(question)}
    first={}
    for a,b in itertools.combinations_with_replacement(given,2):
        used=frozenset({a,b}&stated)
        for value in operations(a,b):
            if value in (a,b) or not used:
                continue
            first.setdefault(value,set()).add(used)
    direct={value for value in targets if any(len(used)>=2 for used in first.get(value,()))}
    double=set()
    for intermediate,uses in first.items():
        for c in given:
            if not any(len(used|({c}&stated))>=2 for used in uses):
                continue
            for value in operations(intermediate,c):
                if value!=intermediate and value!=c and value in targets:
                    double.add(value)
    return {targets[value]:(1 if value in direct else 2) for value in direct|double}


def only_one(values):
    return next(iter(values)) if len(values)==1 else None


def run(root):
    original,source,resume=(root/name for name in ("mmlupro-477-route-confirmation",
        "mmlupro-477-full-batch-development","mmlupro-draft-actions-development"))
    paths=[original/"AUDIT.json",source/"AUDIT.json",resume/"ACQUISITION.json"]
    a,b,c=map(read,paths)
    cohort={row["id"]:row for row in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    start=perf_counter()
    table={qid:covered_choices(row["question"]) for qid,row in cohort.items()}
    enumeration_seconds=perf_counter()-start
    coverage=Counter()
    chosen={}
    for qid,row in cohort.items():
        choices=table[qid]
        gold=next(option for option in options(row["question"]) if numeric_value(option)==numeric_value(row["answer"]))
        one={value for value,depth in choices.items() if depth==1}
        two=set(choices)
        chosen[qid]=(only_one(one),only_one(one or two),only_one(two))
        coverage.update(one_operation_questions=int(bool(one)),two_operation_questions=int(bool(two)),
            gold_covered_one=int(gold in one),gold_covered_two=int(gold in two),
            uniquely_covered_one=int(len(one)==1),uniquely_covered_two=int(len(two)==1),
            uniquely_correct_one=int(len(one)==1 and gold in one),uniquely_correct_two=int(len(two)==1 and gold in two))
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    inputs=audit_v60(root)
    names=("continue_if_capped","unique_one_operation","unique_shallowest","unique_among_all")
    truth=[]
    features_at_gate=[]
    decoded=[]
    allowed=[]
    folds=[]
    seeds=[]
    matched={}
    for name,check in sorted(b["batch_hashes"].items()):
        files=[p/"batches"/name for p in (original,source,resume)]
        assert list(map(portable_voc.hash_file,files))==[a["verified_batches"][name],check,c["batches"][name]]
        old,fast,new=map(read,files)
        seed,ids=fast["seed"],fast["ids"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (old,new))
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        for i,(qid,x,y) in enumerate(zip(ids,old["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(x["problem_id"],x["seed"])==(y["id"],y["seed"])
            assert (qid,seed) not in matched and matched.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            matched[qid,seed]=fold
            truth.append((x["correct"],x["output_tokens"],x["input_tokens_submitted"]+x["output_tokens"]))
            row=cohort[qid]
            values=[float(numeric_value(x)) for x in options(row["question"])]
            features_at_gate.append(np.r_[features(row),draft_features(y,values),len(table[qid]),
                                          sum(depth==1 for depth in table[qid].values())])
            seeds.append(seed)
            folds.append(fold)
            capped=new["arms"]["resume"][0][i]
            base=incumbent(y,capped,inputs[name][i])
            choices=chosen[qid] if capped is None else (None,None,None)
            result=[base]
            coverage_mask=[True]
            for q in choices:
                if q is not None:
                    box=r"\boxed{"+q+"}"
                    result.append((int(grade_answer(box,row["answer"],row["grader"]).correct),
                                   base[1]+len(tokenizer.encode(box,add_special_tokens=False).ids),base[2]))
                else:
                    result.append(base)
                coverage_mask.append(q is not None)
            decoded.append(result)
            allowed.append(coverage_mask)
    assert len(matched)==954 and set(folds)==set(range(5))
    result=stage_replay(names,{"witness_and_draft":np.array(features_at_gate)},
        *np.array(decoded).transpose(2,0,1),np.array(allowed),np.array(truth),np.array(folds),np.array(seeds))
    destination=root/"mmlupro-exact-witness-development"
    destination.mkdir(exist_ok=True)
    target=destination/"AUDIT.json"
    temporary=target.with_suffix(".next")
    record=dict(coverage=dict(coverage),enumeration_seconds=enumeration_seconds,states=len(matched),
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        source_digests={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths},results=result,
        scope="Development. Enumerate binary rational +, -, *, / with up to two operations, at least two distinct "
        "literals stated in the problem and optionally constants 1, 2 or 100. Omit identity steps. Mathematical "
        "reachability of an option is distinct from a semantically valid explanation. No new model calls. "
        "Charge each accepted boxed answer. Wall time is the actual enumeration phase only.")
    temporary.write_text(json.dumps(record,indent=2)+"\n")
    temporary.replace(target)
    print(json.dumps(dict(coverage=coverage,enumeration_seconds=enumeration_seconds),indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
