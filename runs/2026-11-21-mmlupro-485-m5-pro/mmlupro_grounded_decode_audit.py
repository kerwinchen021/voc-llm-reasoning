"""Verify the constrained decoder's full per-stage cost and action utility."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS as PRIOR, proposal
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_grounded_decode import ARMS, CAP, evaluate
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


RECIPES=(*ARMS,"formula_then_plan_if_unmatched","agreement")


def actions(first,second):
    if first is None:
        assert second is None
        return {}
    a,b=first["proof"],second["proof"]
    same=a and b and a["value"]==b["value"]
    return {
        "formula":([first],first if a else None),
        "plan_then_formula":([second],second if b else None),
        "formula_then_plan_if_unmatched":([first],first) if a else ([first,second],second if b else None),
        "agreement":([first,second],first if same else None),
    }


def run(root):
    reference,primary,resume,prior,current=(root/name for name in (
        "mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development",
        "mmlupro-grounded-decode-development"))
    files=[path/name for path,name in ((reference,"AUDIT.json"),(primary,"AUDIT.json"),
        (resume,"ACQUISITION.json"),(prior,"AUDIT.json"),(current,"ACQUISITION.json"))]
    a,b,c,d,e=map(read,files)
    state=read(current/"manifest.json")
    assert (state["status"],state["errors"],state["states"])==("complete",0,954)
    assert e["registration"]["runner"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_grounded_decode.py"))
    assert e["registration"]["source"]==portable_voc.hash_file(files[1])
    assert e["registration"]["parser"]==portable_voc.hash_file(Path(evaluate.__code__.co_filename))
    cohort={row["id"]:row for row in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    v60_inputs=audit_v60(root)
    outcomes=defaultdict(list)
    possible=defaultdict(list)
    observed={}
    features_before=[]
    origin=[]
    folds=[]
    seeds=[]
    attempts=defaultdict(lambda: defaultdict(Counter))
    timing=defaultdict(lambda: dict.fromkeys(ARMS,0.))
    corrective=defaultdict(Counter)
    for filename,digest in sorted(e["batches"].items()):
        paths=[folder/"batches"/filename for folder in (reference,primary,resume,prior,current)]
        expected=[a["verified_batches"][filename],b["batch_hashes"][filename],c["batches"][filename],d["batches"][filename],digest]
        assert list(map(portable_voc.hash_file,paths))==expected
        full,fast,extended,old,structured=map(read,paths)
        ids,seed=fast["ids"],fast["seed"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (full,extended,old,structured))
        fold=sha256(("draft-action-v1|"+filename.split("-",1)[0]).encode()).digest()[0]%5
        for arm,(_,seconds) in structured["arms"].items():
            timing[seed][arm]+=seconds
        for i,(qid,baseline,row) in enumerate(zip(ids,full["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(baseline["problem_id"],baseline["seed"])==(row["id"],row["seed"])
            assert (qid,seed) not in observed and observed.get((qid,next(k for k in SEEDS if k!=seed)),fold)==fold
            observed[qid,seed]=fold
            origin.append((baseline["correct"],baseline["output_tokens"],baseline["input_tokens_submitted"]+baseline["output_tokens"]))
            folds.append(fold)
            seeds.append(seed)
            offers=options(cohort[qid]["question"])
            values=[float(numeric_value(v)) for v in offers]
            late=row.get("late_readout") or {}
            original_answer=proposal(row["accepted"],offers)
            draft_answer=proposal((row["answer"] or {}).get("text",""),offers)
            features_before.append(np.r_[features(cohort[qid]),draft_features(row,values),prefix_features(row,values),
                bool(late),late.get("margin",0.),original_answer is not None,draft_answer is not None,
                draft_answer is not None and original_answer==draft_answer])
            resume_branch=extended["arms"]["resume"][0][i]
            base=incumbent(row,resume_branch,v60_inputs[filename][i])
            outcomes["continue_if_capped"].append(base)
            possible["continue_if_capped"].append(True)
            first,second=(structured["arms"][arm][0][i] for arm in ARMS)
            assert resume_branch is None or (first is None and second is None)
            recipes=actions(first,second)
            for arm,slot in zip(ARMS,(first,second),strict=True):
                if slot:
                    counter=attempts[seed][arm]
                    counter.update(attempts=1,hit=int(slot["correct"]==1),model_drawn=slot["generated"],
                                   submitted=slot["submitted"],at_cap=int(len(slot["token_ids"])==CAP))
                    counter[slot["reason"]]+=1
            gains=[]
            for arm in RECIPES:
                draws,pick=recipes.get(arm,([],None))
                gen=sum(draw["generated"] for draw in draws)
                inp=sum(draw["submitted"] for draw in draws)
                if pick:
                    beam=r"\boxed{"+pick["proof"]["choice"]+"}"
                    gen+=len(tokenizer.encode(beam,add_special_tokens=False).ids)
                hit=pick["correct"] if pick else base[0]
                outcomes[arm].append((hit,base[1]+gen,base[2]+inp))
                possible[arm].append(first is not None)
                gains.append(hit>base[0])
            earlier=[]
            for arm in PRIOR:
                trial=old["arms"][arm][0][i] if resume_branch is None else None
                if trial:
                    outcomes[arm].append((trial["correct"],base[1]+trial["generated"],base[2]+trial["submitted"]))
                    earlier.append(trial["correct"]>base[0])
                else:
                    outcomes[arm].append(base)
                possible[arm].append(trial is not None)
            corrective[seed][str((any(gains),any(earlier)))]+=1
    assert len(observed)==954 and set(folds)==set(range(5))
    results={}
    for case,arms in (("structured",RECIPES),("with_prior_corrections",(*PRIOR,*RECIPES))):
        labels=("continue_if_capped",*arms)
        grid=np.array([outcomes[label] for label in labels]).transpose(2,1,0)
        allowed=np.column_stack([possible[label] for label in labels])
        results[case]=stage_replay(labels,{"before_formula":np.array(features_before)},*grid,allowed,
                                    np.array(origin),np.array(folds),np.array(seeds))
    old_results=read(resume/"AUDIT.json")["results"]["always_resume_then_uncapped_correction"]["incumbent"]
    for seed,cmp in results["structured"]["incumbent"].items():
        assert all(cmp[k]==old_results[str(seed)][k] for k in ("correct","generated_saving_pct","total_saving_pct"))
    report=dict(registration=state["registration"],runner_sha256=portable_voc.hash_file(Path(__file__)),
        source_digests={str(path.relative_to(root)):portable_voc.hash_file(path) for path in files},
        states=len(observed),batches=len(e["batches"]),branches=attempts,component_seconds=timing,
        corrective_opportunity_overlap=corrective,results=results,
        scope="Exposed development only. Both conditions physically decode an expression with a bounded grammar. "
        "All generation and submissions are charged, including the optional plan and any failed decoding. Accepted "
        "resolved outputs conservatively pay their full emitted boxed tokenization. Accuracy is graded separately. "
        "Policy scores and costs use nested held-batch replay. Measured time applies to branches only.")
    target=current/"AUDIT.json"
    scratch=target.with_suffix(".next")
    scratch.write_text(json.dumps(report,indent=2)+"\n")
    scratch.replace(target)
    print("Verified",len(observed),"paired states in",len(e["batches"]),"batches.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
