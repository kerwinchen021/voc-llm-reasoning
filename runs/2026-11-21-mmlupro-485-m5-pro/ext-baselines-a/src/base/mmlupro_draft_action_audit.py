"""Cross-fit decisions at the two different draft checkpoints with exact ledgers."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import inf, isclose
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mathbench_route_development import fit_ridge, prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS as BOUNDED, proposal
from mmlupro_draft_actions import CAPS
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


PRICES = (None, 0., .00005, .000125, .00025, .0005, .001, .002, .004, .008)
PENALTIES = (20., 80., 240.)
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?")
WORDS = re.compile(r"\w+|[=+*/^%]", re.ASCII)
MARKERS = (
    r"\b(?:wait|oops|wrong|mistake|actually|contradiction)\b",
    r"\b(?:closest|approximately|round|estimate|option|choices)\b",
    r"\b(?:therefore|thus|hence|result|final)\b",
    r"\b(?:need|another|however|but|instead|check)\b",
)


def numeric_mention(text, values):
    numbers = []
    for word in NUMBER.findall(text):
        try:
            parsed = numeric_value(word)
        except (ValueError, ZeroDivisionError):
            continue
        try:
            number = float(parsed)
        except OverflowError:
            # Count a valid mention even if it cannot match a finite displayed option.
            number = inf if parsed>0 else -inf
        numbers.append(number)
    matched = {value for value in values if any(isclose(value, number, abs_tol=1e-8, rel_tol=1e-8) for number in numbers)}
    return len(numbers), len(matched)


def draft_features(row, values):
    draft = row["answer"] or {}
    text = draft.get("text", "").casefold()
    words = WORDS.findall(text)
    trigrams = list(zip(words, words[1:], words[2:]))
    largest_repeat = max(Counter(trigrams).values(), default=0)
    return [len(draft.get("token_ids", [])), len(words), len(words)-len(set(words)), largest_repeat,
            len(trigrams)-len(set(trigrams)), len(text.splitlines()), text.count("="), text.count("\\boxed"),
            *[draft.get("finish_reason") == reason for reason in ("box", "eos", "length")],
            *[len(re.findall(pattern, section)) for section in (text, text[-280:]) for pattern in MARKERS],
            *numeric_mention(text, values), *numeric_mention(text[-280:], values)]


def stage_replay(labels, design, hits, generated, submitted, possible, baseline, folds, seeds,
                 study_seeds=SEEDS):
    ids = np.arange(len(folds))
    index = np.arange(len(labels))

    def stats(rows, action):
        h = hits[rows, action]
        g = generated[rows, action]
        t = g + submitted[rows, action]
        result = {}
        for seed in study_seeds:
            sel = seeds[rows] == seed
            original_hit, original_g, original_t = baseline[rows[sel]].sum(axis=0)
            old = hits[rows[sel], 0]
            selected = h[sel]
            n = int(sel.sum())
            result[seed] = dict(n=n, correct=int(selected.sum()), original_correct=int(original_hit),
                delta_pp=float(100*(selected.sum()-original_hit)/n),
                generated_per_question=float(g[sel].mean()), total_per_question=float(t[sel].mean()),
                generated_saving_pct=float(100*(1-g[sel].sum()/original_g)),
                total_saving_pct=float(100*(1-t[sel].sum()/original_t)),
                better_than_incumbent=int(np.sum(selected>old)), worse_than_incumbent=int(np.sum(selected<old)),
                actions=dict(zip(labels,np.bincount(action[sel],minlength=len(labels)).tolist(),strict=True)))
        return result

    targets = {}
    for arm in index[1:]:
        targets[arm] = np.c_[hits[:, arm]-hits[:, 0],generated[:, arm]-generated[:, 0]]

    def predict(matrix, training, test, penalty):
        result = np.zeros((len(test),len(labels),2))
        for arm in index[1:]:
            chosen = training[possible[training, arm]]
            assert len(chosen) > 0
            result[:,arm,:] = fit_ridge(matrix[chosen],matrix[test],targets[arm][chosen],penalty)
        return result

    def choose(prediction, rows, price):
        if price is None:
            return np.zeros(len(rows),dtype=int)
        gain = prediction[:,:,0] - price * prediction[:,:,1]
        return np.argmax(np.where(possible[rows],gain,-np.inf),axis=1)

    report={"incumbent":stats(ids,np.zeros(len(ids),dtype=int)),"always":{},"nested":{},"hindsight":{}}
    for arm, name in enumerate(labels[1:],start=1):
        report["always"][name]=stats(ids,np.where(possible[:,arm],arm,0))
    for name,matrix in design.items():
        decisions=np.zeros(len(ids),dtype=int)
        selected={}
        for fold in sorted(set(folds)):
            training,test=ids[folds!=fold],ids[folds==fold]
            candidates=[]
            for penalty in PENALTIES:
                oof=np.empty((len(training),len(labels),2))
                for inner in sorted(set(folds[training])):
                    i=folds[training]==inner
                    oof[i]=predict(matrix,training[~i],training[i],penalty)
                for price in PRICES:
                    measured=stats(training,choose(oof,training,price))
                    worst_saving=min(v["generated_saving_pct"] for v in measured.values())
                    if worst_saving>=50:
                        worst_accuracy=min(v["delta_pp"] for v in measured.values())
                        candidates.append((worst_accuracy,worst_saving,penalty,price))
            if candidates:
                _,_,penalty,price=max(candidates,key=lambda entry: entry[:2])
                decisions[test]=choose(predict(matrix,training,test,penalty),test,price)
                selected[int(fold)]=dict(penalty=penalty,price=price)
            else:
                selected[int(fold)]=None
        report["nested"][name]=dict(by_seed=stats(ids,decisions),chosen_by_fold=selected)

    choices=np.zeros(len(ids),dtype=int)
    infeasible={}
    for seed in study_seeds:
        rows=ids[seeds==seed]
        cost=generated[rows].ravel()
        hit=hits[rows].ravel()
        one_pick=np.repeat(np.eye(len(rows)),len(labels),axis=1)
        max_gen=baseline[rows,1].sum()//2
        minimum = int(np.where(possible[rows],generated[rows],np.inf).min(axis=1).sum())
        if minimum>max_gen:
            infeasible[seed]=dict(minimum_generated=minimum,maximum_generated=int(max_gen))
            continue
        solution=milp(cost/(1+cost.sum())-hit,integrality=np.ones(len(cost)),
            bounds=Bounds(np.zeros(len(cost)),possible[rows].ravel().astype(int)),
            constraints=LinearConstraint(np.vstack((one_pick,cost)),
                np.r_[np.ones(len(rows)),-np.inf],np.r_[np.ones(len(rows)),max_gen]),
            options={"time_limit":15.})
        assert solution.status==0,solution.message
        chosen=np.argmax(solution.x.reshape(len(rows),len(labels)),axis=1)
        assert possible[rows,chosen].all() and generated[rows,chosen].sum()<=max_gen
        choices[rows]=chosen
    report["hindsight"]=stats(ids,choices)
    if infeasible:
        for seed in infeasible:
            del report["hindsight"][seed]
        report["hindsight_infeasible"]=infeasible
    return report


def run(root):
    original,primary,draft,correction=(root/name for name in (
        "mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development"))
    audits=[path/name for path,name in ((original,"AUDIT.json"),(primary,"AUDIT.json"),
                                      (draft,"ACQUISITION.json"),(correction,"AUDIT.json"))]
    a,b,c,d=map(read,audits)
    assert read(draft/"manifest.json")["status"]=="complete"
    assert c["registration"]["caps"]==CAPS
    assert [portable_voc.hash_file(path) for path in audits[:2]]==[c["registration"][k] for k in ("reference","primary")]
    assert c["registration"]["runner"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_draft_actions.py"))
    submitted=audit_v60(root)
    cohort={row["id"]:row for row in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    before,after,metrics,seed_values,folds=[],[],[],[],[]
    outcomes=defaultdict(list)
    availability=defaultdict(list)
    seen={}
    routing_seconds=0.
    timed=defaultdict(lambda: dict.fromkeys(CAPS,0.))
    for name,digest in sorted(c["batches"].items()):
        paths=[folder/"batches"/name for folder in (original,primary,draft,correction)]
        assert list(map(portable_voc.hash_file,paths))==[a["verified_batches"][name],b["batch_hashes"][name],digest,d["batches"][name]]
        old,cheap,branches,corr=map(read,paths)
        ids,seed=old["ids"],old["seed"]
        assert all((item["ids"],item["seed"])==(ids,seed) for item in (cheap,branches,corr))
        for arm,(_,time_elapsed) in branches["arms"].items():
            timed[seed][arm]+=time_elapsed
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        for i,(qid,row,base) in enumerate(zip(ids,cheap["rows"],old["arms"]["original70"]["rows"],strict=True)):
            assert (qid,seed)==(row["id"],row["seed"])==(base["problem_id"],base["seed"])
            assert (qid,seed) not in seen and seen.get((qid, next(s for s in SEEDS if s!=seed)),fold)==fold
            seen[qid,seed]=fold
            seed_values.append(seed)
            folds.append(fold)
            metrics.append((base["correct"],base["output_tokens"],base["output_tokens"]+base["input_tokens_submitted"]))
            offers=options(cohort[qid]["question"])
            values=[float(numeric_value(v)) for v in offers]
            start=perf_counter()
            q=features(cohort[qid])
            early=np.r_[q,draft_features(row,values)]
            late=row.get("late_readout") or {}
            boxed=proposal((row["answer"] or {}).get("text",""),offers)
            selected=proposal(row["accepted"],offers)
            before.append(early)
            after.append(np.r_[early,prefix_features(row,values),bool(late),
                               late.get("margin",0.),boxed is not None,selected is not None,
                               boxed is not None and selected==boxed])
            routing_seconds+=perf_counter()-start
            hit,gen,inp=int(row["correct"]),row["output_tokens"],submitted[name][i]
            outcomes["v60"].append((hit,gen,inp))
            availability["v60"].append(True)
            resumes=branches["arms"]["resume"][0][i]
            if resumes is not None and resumes["complete"]:
                shared=row["ledger"]["prefix"]+row["ledger"]["answer"]
                inputs=len(row["state"]["prompt"])+resumes["submitted"]-row["ledger"]["answer"]
                outcomes["resume"].append((resumes["correct"],shared+resumes["generated"],inputs+resumes["submitted"]))
            else:
                outcomes["resume"].append((hit,gen+(resumes["generated"] if resumes else 0),
                                           inp+(resumes["submitted"] if resumes else 0)))
            availability["resume"].append(resumes is not None)
            for arm,x in (("check_draft",branches["arms"]["check_draft"][0][i]),
                          *((arm,corr["arms"][arm][0][i]) for arm in BOUNDED)):
                outcomes[arm].append((x["correct"],gen+x["generated"],inp+x["submitted"]) if x else (hit,gen,inp))
                availability[arm].append(x is not None)
    assert len(seen)==len(cohort)*len(SEEDS)==954 and set(folds)==set(range(5))
    results={}
    baseline=np.array(metrics)
    groups=np.array(folds)
    seeds=np.array(seed_values)
    early=np.array(before)
    late=np.array(after)
    question_slice=slice(0,len(q))
    for mode,arms,design in (
        ("at_cap",("resume",),{"question_only":early[:,question_slice],"with_truncated_draft":early}),
        ("completed_draft",("check_draft",),{"question_only":late[:,question_slice],"with_paid_draft":late}),
        ("completed_draft_prior_menu",BOUNDED,{"with_paid_draft":late}),
        ("completed_draft_expanded_menu",(*BOUNDED,"check_draft"),{"with_paid_draft":late}),
    ):
        labels=("v60",*arms)
        data=np.array([outcomes[arm] for arm in labels]).transpose(1,0,2)
        available=np.column_stack([availability[arm] for arm in labels])
        results[mode]=stage_replay(labels,design,*data.transpose(2,0,1),available,
                                   baseline,groups,seeds)

    arms=(*BOUNDED,"check_draft")
    capped=np.array(availability["resume"])
    no_correction=np.where(capped[:,None],outcomes["resume"],outcomes["v60"])
    data=np.stack([no_correction,*[np.array(outcomes[arm]) for arm in arms]],axis=1)
    available=np.column_stack([np.ones(len(capped),dtype=bool),
                               *[~capped & np.array(availability[arm]) for arm in arms]])
    results["always_resume_then_uncapped_correction"]=stage_replay(
        ("continue_if_capped",*arms),{"with_paid_draft":late},
        *data.transpose(2,0,1),available,baseline,groups,seeds)
    receipt=dict(source_digests={str(p.relative_to(root)):portable_voc.hash_file(p) for p in audits},
        runner_sha256=portable_voc.hash_file(Path(__file__)),states=len(seen),batches=len(c["batches"]),
        component_seconds=c["component_seconds"],component_seconds_by_seed=timed,
        calls=c["calls"],feature_extraction_seconds=routing_seconds,
        results=results, scope="Development only. At-cap decisions only consume the truncated first draft. "
        "A completed new numerical box replaces terminal recovery. Otherwise replay the untouched terminal recovery and "
        "charge all extra resume costs. Post-draft decisions pay all incumbent input and output, including the readout. "
        "The post-hoc composition resumes every capped draft and permits a correction only after an uncapped draft. "
        "Both seeds share a model and held-out batch fold. Hindsight uses future correctness with a separate oracle "
        "per seed. Timings are measured action components. Online policy timing still requires fresh execution.")
    path=draft/"AUDIT.json"
    temporary=path.with_suffix(".next")
    temporary.write_text(json.dumps(receipt,indent=2)+"\n")
    temporary.replace(path)
    print("Verified",len(seen),"states and",len(c["batches"]),"batches.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
