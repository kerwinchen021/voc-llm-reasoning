"""Replay executable arithmetic corrections without hiding failed attempts or input costs."""

import ast
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_exact_correction import ASSIGN, EXAMPLES, NUM, PROMPTS, STRUCTURAL, evaluate, roots
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value
from voc_controller.state import normalize_math


RECIPES=("decompose", "normalize", "agreement", "normalize_on_failure", "linked_decompose", "linked_normalize")
DEMONSTRATION={arm:{Fraction(x) for x in NUM.findall(text)}-STRUCTURAL for arm,text in EXAMPLES.items()}


def failure_detail(question,trial,arm):
    if trial["reason"]!="cannot_execute":
        return trial["reason"]
    allowed=roots(question)|STRUCTURAL
    variables={}
    for row in trial["draw"]["text"].strip().splitlines()[:8]:
        match=ASSIGN.fullmatch(normalize_math(row.strip().casefold()))
        if match is None:
            continue
        name,source=match.groups()
        source=source.strip()
        try:
            tree=ast.parse(source,mode="eval")
            variables[name]=evaluate(tree.body,source,variables,allowed)
        except (SyntaxError,ValueError,ZeroDivisionError,OverflowError) as error:
            if isinstance(error,ValueError) and str(error)=="Unstated operand":
                literals={Fraction(ast.get_source_segment(source,node)) for node in ast.walk(tree)
                          if isinstance(node,ast.Constant) and type(node.value) in (int,float)}
                missing={value for value in literals if value not in allowed and -value not in allowed}
                return "unstated_demonstration_literal" if missing&DEMONSTRATION[arm] else "other_unstated_literal"
            return "other_execution_failure"
    return "other_execution_failure"


def uses_intermediate(trial):
    proof=trial["proof"]
    terminal=re.search(r"(?im)^\s*answer\s*=\s*(.+)$",trial["draw"]["text"])
    return bool(proof and proof["operations"]>=2 and terminal and re.search(r"[a-z]",terminal[1],re.I))


def alternatives(trials):
    first, second = (trials[name] for name in PROMPTS)
    left,right = first["proof"],second["proof"]
    agreed = left and right and left["value"]==right["value"]
    return {
        "decompose":([first],first if left else None),
        "normalize":([second],second if right else None),
        "agreement":([first,second],first if agreed else None),
        "normalize_on_failure":([first],first) if left else ([first,second],second if right else None),
        "linked_decompose":([first],first if uses_intermediate(first) else None),
        "linked_normalize":([second],second if uses_intermediate(second) else None),
    }


def run(root):
    reference,primary,resume,prior,measured=(root/name for name in (
        "mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development",
        "mmlupro-exact-correction-development"))
    paths=[folder/name for folder,name in ((reference,"AUDIT.json"),(primary,"AUDIT.json"),
        (resume,"ACQUISITION.json"),(prior,"AUDIT.json"),(measured,"ACQUISITION.json"))]
    a,b,c,d,e=map(read,paths)
    assert read(measured/"manifest.json")["status"]=="complete"
    assert e["registration"]["runner"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_exact_correction.py"))
    assert all(portable_voc.hash_file(root/name/"AUDIT.json")==expected for name,expected in e["registration"]["inputs"].items())
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    cohort={x["id"]:x for x in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    input_ledger=audit_v60(root)
    baseline=[]
    design=[]
    folds=[]
    seeds=[]
    expected=[]
    outcomes=defaultdict(list)
    available=defaultdict(list)
    reasons=defaultdict(lambda: defaultdict(Counter))
    raw=defaultdict(lambda: defaultdict(Counter))
    timed=defaultdict(lambda: dict.fromkeys(PROMPTS,0.))
    seen={}
    for name,digest in sorted(e["batches"].items()):
        files=[folder/"batches"/name for folder in (reference,primary,resume,prior,measured)]
        assert list(map(portable_voc.hash_file,files))==[
            a["verified_batches"][name],b["batch_hashes"][name],c["batches"][name],d["batches"][name],digest]
        orig,fast,continued,correction,calculator=map(read,files)
        ids,seed=fast["ids"],fast["seed"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (orig,continued,correction,calculator))
        assert calculator["source"]==b["batch_hashes"][name]
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        for arm,(_,seconds) in calculator["arms"].items():
            timed[seed][arm]+=seconds
        for i,(qid,old,row) in enumerate(zip(ids,orig["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(old["problem_id"],old["seed"])==(row["id"],row["seed"])
            assert (qid,seed) not in seen and seen.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            seen[qid,seed]=fold
            seeds.append(seed)
            folds.append(fold)
            capped=continued["arms"]["resume"][0][i]
            base=incumbent(row,capped,input_ledger[name][i])
            outcomes["continue_if_capped"].append(base)
            available["continue_if_capped"].append(True)
            baseline.append((old["correct"],old["output_tokens"],old["output_tokens"]+old["input_tokens_submitted"]))
            offered=options(cohort[qid]["question"])
            values=[float(numeric_value(x)) for x in offered]
            late=row.get("late_readout") or {}
            current=proposal(row["accepted"],offered)
            first_box=proposal((row["answer"] or {}).get("text",""),offered)
            design.append(np.r_[features(cohort[qid]),draft_features(row,values),prefix_features(row,values),
                                bool(late),late.get("margin",0.),current is not None,first_box is not None,
                                first_box is not None and first_box==current])

            trials={arm:calculator["arms"][arm][0][i] for arm in PROMPTS}
            present=all(trials.values())
            assert present or not any(trials.values())
            assert capped is None or not present
            for arm,trial in trials.items():
                if trial:
                    reasons[arm][seed][failure_detail(cohort[qid]["question"],trial,arm)]+=1
            recipes=alternatives(trials) if present else {}
            menu_gain=False
            for name_ in RECIPES:
                attempts,chosen=recipes.get(name_,([],None))
                proof=chosen["proof"] if chosen else None
                gen=sum(x["generated"] for x in attempts)
                inp=sum(x["submitted"] for x in attempts)
                emission=len(tokenizer.encode(r"\boxed{"+proof["choice"]+"}",add_special_tokens=False).ids) if proof else 0
                hit=chosen["correct"] if proof else base[0]
                menu_gain |= hit>base[0]
                outcomes[name_].append((hit,base[1]+gen+emission,base[2]+inp))
                available[name_].append(present)
                if present:
                    raw[name_][seed].update(calls=len(attempts),rows=1,accepted=int(proof is not None),
                        accepted_correct=int(proof is not None and hit),gains=int(hit>base[0]),
                        losses=int(hit<base[0]),submitted=inp,generated=gen,emitted=emission)
            prior_gain=False
            for arm in ARMS:
                trial=correction["arms"][arm][0][i] if capped is None else None
                available[arm].append(trial is not None)
                outcomes[arm].append((trial["correct"],base[1]+trial["generated"],base[2]+trial["submitted"]) if trial else base)
                prior_gain |= bool(trial and trial["correct"]>base[0])
            expected.append((seed,menu_gain,prior_gain))
    assert len(seen)==954 and set(folds)==set(range(5))
    overlap={seed:dict(calculator_only=0,prior_only=0,both=0,neither=0) for seed in SEEDS}
    for seed,exact,prior_gain in expected:
        key={(True,False):"calculator_only",(False,True):"prior_only",(True,True):"both",(False,False):"neither"}[exact,prior_gain]
        overlap[seed][key]+=1
    results={}
    for mode,arms in (("calculator",RECIPES),("prior",ARMS),("combined",(*ARMS,*RECIPES))):
        names=("continue_if_capped",*arms)
        data=np.array([outcomes[name] for name in names]).transpose(2,1,0)
        allowed=np.column_stack([available[name] for name in names])
        results[mode]=stage_replay(names,{"pre_correction":np.array(design)},*data,allowed,
                                   np.array(baseline),np.array(folds),np.array(seeds))
    proven=read(resume/"AUDIT.json")["results"]["always_resume_then_uncapped_correction"]["incumbent"]
    for seed,result in results["calculator"]["incumbent"].items():
        assert all(result[k]==proven[str(seed)][k] for k in ("correct","generated_saving_pct","total_saving_pct"))
    receipt=dict(registration=e["registration"],runner_sha256=portable_voc.hash_file(Path(__file__)),
        source_digests={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths},
        states=len(seen),batches=len(e["batches"]),component_seconds=timed,raw_counts=raw,
        verification_reasons=reasons,opportunities=overlap,results=results,
        scope="Development only. The calculator sees only the original problem stem, without candidate or prior answers. "
        "Every attempt consumes its actual prompt and generated output regardless of acceptance. Accepted externally "
        "calculated boxes are additionally charged their full emitted tokenization. Exact arithmetic and a matching "
        "option establish numerical executability, while accuracy is graded separately. Held batch folds share two "
        "seeds. The adaptation replays input and output ledgers; latency measures new branch components only.")
    output=measured/"AUDIT.json"
    scratch=output.with_suffix(".next")
    scratch.write_text(json.dumps(receipt,indent=2)+"\n")
    scratch.replace(output)
    print("Verified",len(seen),"paired states in",len(e["batches"]),"batches.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
