"""Fit and audit a two-stage correction policy on physically acquired development traces."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge, prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_draft_action_audit import draft_features
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_short_confidence_audit import confidence_features
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value
from voc_controller.state import verification


PRICES=(None,0.,.00015,.00035,.0006,.001,.0015,.003,.006)
THRESHOLDS=(0.,.025,.075,.15)
PENALTIES=(40.,160.)
MODES=("direct_accept", "learned_accept", "learned_with_judge")


def text_evidence(text,chosen):
    claims=[r for line in text.splitlines() if (r:=verification(line))]
    valid=[r for r in claims if r["valid"]]
    number=numeric_value(chosen) if chosen else None
    terminal=claims[-1] if claims else None
    return [len(text),text.count("\n"),text.count("="),len(claims),len(valid),
            len(claims)-len(valid),bool(terminal and terminal["valid"]),
            bool(terminal and number==numeric_value(terminal["computed_left"])),
            bool(valid and any(number==numeric_value(row["computed_left"]) for row in valid)),
            len(re.findall(r"\b(?:wait|wrong|correction|error|approximately|closest)\b",text,re.I))]


def trial_features(trial,prior,opts):
    if trial is None:
        return np.zeros(16)
    choice=trial["choice"]
    left,right=(float(numeric_value(x)) if x else 0. for x in (prior,choice))
    return [*text_evidence(trial["text"],choice),trial["generated"],trial.get("margin",0.),
            "margin" in trial,choice in opts,right==left,abs(right-left)/max(1.,abs(right),abs(left))]


def judge_features(item):
    if item is None:
        return [0.]*9,0,0
    columns=[1.]
    generated=submitted=0
    for variant in ("values_only","calculations"):
        vote=item[variant]
        a,b=vote["forward"],vote["backward"]
        columns.extend([(a+b)/2,min(a,b),abs(a-b),float(min(a,b)>0)])
        generated+=vote["generated"]
        submitted+=vote["submitted"]
    return columns,generated,submitted


def assess(folds,seeds,baseline,base,x_pre,x_post,x_judge,trial,available,disagreement,extra):
    n=len(folds)
    indices=np.arange(n)
    rows=np.arange(len(ARMS))
    target=trial[:,:,0]-base[:,None,0]
    comparisons={}

    def summarize(ids,actions,accept):
        retry=actions>0
        key=np.maximum(0,actions-1)
        actual=retry&accept[ids,key]
        hit=np.where(actual,trial[ids,key,0],base[ids,0])
        add=np.where(retry[:,None],cost[ids,key],0)
        generated=base[ids,1]+add[:,0]
        total=generated+base[ids,2]+add[:,1]
        answer={}
        for seed in SEEDS:
            use=seeds[ids]==seed
            points=ids[use]
            orig,gen,tok=baseline[points].sum(axis=0)
            before=base[points,0]
            answer[seed]=dict(n=int(use.sum()),correct=int(hit[use].sum()),original_correct=int(orig),
                accuracy_delta_pp=float(100*(hit[use].sum()-orig)/use.sum()),
                generated_saving_pct=float(100*(1-generated[use].sum()/gen)),
                total_saving_pct=float(100*(1-total[use].sum()/tok)),
                trials=int(retry[use].sum()),accepted_different=int((actual&disagreement[ids,key])[use].sum()),
                gains=int((hit[use]>before).sum()),losses=int((hit[use]<before).sum()),
                selected=dict(zip(("continue_if_capped",*ARMS),np.bincount(actions[use],minlength=len(ARMS)+1).tolist(),strict=True)))
        return answer

    for mode in MODES:
        learned=mode!="direct_accept"
        with_judge=mode=="learned_with_judge"
        post=x_judge if with_judge else x_post
        cost=trial[:,:,1:]+extra if with_judge else trial[:,:,1:]
        cache={}

        def post_predictions(train,test,penalty):
            signature=(tuple(sorted(set(folds[train]))),tuple(sorted(set(folds[test]))),penalty)
            if signature in cache:
                return cache[signature]
            prediction=np.zeros((len(test),len(ARMS)))
            if not learned:
                prediction.fill(1.)
            else:
                for arm in rows:
                    subset=train[disagreement[train,arm]]
                    estimate=fit_ridge(post[arm,subset],post[arm,test],target[subset,arm,None],penalty)
                    prediction[:,arm]=estimate[:,0]
            cache[signature]=prediction
            return prediction

        def accepted(pred,idx,threshold):
            return (pred>threshold)&disagreement[idx]

        def crossfit_pre(train,test,penalty,threshold):
            # Train the request selector on post-decision outcomes from other folds.
            # Training the verifier on those outcomes directly would leak labels into the selector.
            cross=np.zeros((len(train),len(ARMS)))
            for fold in sorted(set(folds[train])):
                use=folds[train]==fold
                cross[use]=post_predictions(train[~use],train[use],penalty)
            after=accepted(cross,train,threshold)
            estimate=np.zeros((len(test),len(ARMS),2))
            for arm in rows:
                use=available[train,arm]
                weighted=np.c_[target[train,arm]*after[:,arm],cost[train,arm,0]]
                estimate[:,arm,:]=fit_ridge(x_pre[train[use]],x_pre[test],weighted[use],penalty)
            return estimate,accepted(post_predictions(train,test,penalty),test,threshold)

        def choose(point,idx,price):
            if price is None:
                return np.zeros(len(idx),dtype=int)
            values=point[:,:,0]-price*np.maximum(0.,point[:,:,1])
            values=np.where(available[idx],values,-np.inf)
            return np.argmax(np.c_[np.zeros(len(idx)),values],axis=1)

        decisions=np.zeros(n,dtype=int)
        after=np.zeros_like(disagreement)
        outer_choices={}
        for fold in sorted(set(folds)):
            train,test=indices[folds!=fold],indices[folds==fold]
            candidates=[]
            for penalty in PENALTIES:
                for threshold in THRESHOLDS if learned else (0.,):
                    scores=np.empty((len(train),len(ARMS),2))
                    accepts=np.zeros_like(disagreement)
                    for inner in sorted(set(folds[train])):
                        use=folds[train]==inner
                        scores[use],accepts[train[use]]=crossfit_pre(train[~use],train[use],penalty,threshold)
                    for price in PRICES:
                        table=summarize(train,choose(scores,train,price),accepts)
                        saving=min(v["generated_saving_pct"] for v in table.values())
                        if saving>=50.:
                            candidates.append((min(x["accuracy_delta_pp"] for x in table.values()),saving,
                                               penalty,threshold,price))
            if candidates:
                _,_,penalty,threshold,price=max(candidates,key=lambda item:item[:2])
            else:
                penalty,threshold,price=PENALTIES[0],0.,None
            est,after[test]=crossfit_pre(train,test,penalty,threshold)
            decisions[test]=choose(est,test,price)
            outer_choices[int(fold)]=dict(penalty=penalty,threshold=threshold,price=price)
        maximum={}
        for seed in SEEDS:
            use=seeds==seed
            can=(target[use]==1)&after[use]&available[use]
            best=np.min(np.where(can,cost[use,:,0],np.inf),axis=1)
            pool=np.sort(best[np.isfinite(best)])
            budget=baseline[use,1].sum()*.5-base[use,1].sum()
            gains=int((np.cumsum(pool)<=budget).sum())
            maximum[seed]=dict(accepted_gains_any=int(np.sum(can.any(axis=1))),
                accepted_gains_within_budget=gains,correct_at_best_trigger=int(base[use,0].sum()+gains),
                maximum_extra_generated_budget=int(budget))
        comparisons[mode]=dict(by_seed=summarize(indices,decisions,after),
            keep_baseline=summarize(indices,np.zeros(n,dtype=int),after),
            folds=outer_choices,with_hindsight_trigger=maximum)
    return comparisons


def run(root):
    folders=[root/name for name in ("mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development",
        "mmlupro-short-confidence-development","mmlupro-uncapped-judge-development")]
    paths=[folder/name for folder,name in zip(folders,("AUDIT.json","AUDIT.json","ACQUISITION.json",
        "AUDIT.json","ACQUISITION.json","ACQUISITION.json"),strict=True)]
    a,b,c,d,e,f=map(read,paths)
    names=(a["verified_batches"],b["batch_hashes"],c["batches"],d["batches"],e["batches"],f["batches"])
    cohort={r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    submitted=audit_v60(root)
    folds,seeds,baseline,base,pre=[],[],[],[],[]
    post,judge,trial,costs,available,disagreement=([[],[]] for _ in range(6))
    seen={}
    start=perf_counter()
    for file in sorted(e["batches"]):
        assets=[p/"batches"/file for p in folders]
        assert [portable_voc.hash_file(p) for p in assets]==[index[file] for index in names]
        ref,primary,resume,bounded,telemetry,votes=map(read,assets)
        ids,seed=primary["ids"],primary["seed"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (ref,resume,bounded,telemetry,votes))
        fold=sha256(("draft-action-v1|"+file.split("-",1)[0]).encode()).digest()[0]%5
        for i,(qid,x,y) in enumerate(zip(ids,ref["arms"]["original70"]["rows"],primary["rows"],strict=True)):
            assert (qid,seed)==(x["problem_id"],x["seed"])==(y["id"],y["seed"])
            assert (qid,seed) not in seen and seen.get((qid,next(t for t in SEEDS if t!=seed)),fold)==fold
            seen[qid,seed]=fold
            folds.append(fold)
            seeds.append(seed)
            baseline.append((x["correct"],x["output_tokens"],x["output_tokens"]+x["input_tokens_submitted"]))
            cap=resume["arms"]["resume"][0][i]
            fixed=incumbent(y,cap,submitted[file][i])
            base.append(fixed)
            offered=options(cohort[qid]["question"])
            values=[float(numeric_value(q)) for q in offered]
            option=proposal(y["accepted"],offered)
            draft=(y["answer"] or {}).get("text","")
            old_answer=proposal(draft,offered)
            late=y.get("late_readout") or {}
            obs=np.r_[features(cohort[qid]),draft_features(y,values),prefix_features(y,values),
                confidence_features(telemetry["scores"][qid]),text_evidence(draft,option),
                bool(late),late.get("margin",0.),option is not None,old_answer is not None,old_answer==option]
            pre.append(obs)
            for j,arm in enumerate(ARMS):
                candidate=bounded["arms"][arm][0][i] if cap is None else None
                vote=votes["arms"][arm][i]
                different=bool(candidate and candidate["choice"]!=option)
                if option is not None:
                    assert bool(vote)==different
                    if candidate and not different:
                        assert candidate["correct"]==fixed[0]
                evidence=trial_features(candidate,option,offered)
                post[j].append(np.r_[obs,evidence])
                features_j,gen,inp=judge_features(vote)
                judge[j].append(np.r_[obs,evidence,features_j])
                costs[j].append((gen,inp))
                available[j].append(candidate is not None)
                disagreement[j].append(different)
                trial[j].append((candidate["correct"],candidate["generated"],candidate["submitted"]) if candidate else (fixed[0],0,0))
    assert len(seen)==954 and set(folds)==set(range(5))
    vectors=[np.array(x) for x in (folds,seeds,baseline,base,pre,post,judge)]
    met=np.array(trial).transpose(1,0,2)
    report=assess(*vectors,met,np.array(available).T,np.array(disagreement).T,np.array(costs).transpose(1,0,2))
    destination=root/"mmlupro-two-stage-correction-development"
    destination.mkdir(exist_ok=True)
    output=destination/"AUDIT.json"
    tmp=output.with_suffix(".next")
    receipt=dict(states=len(seen),batches=len(e["batches"]),analysis_seconds=perf_counter()-start,
        sources={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths},
        source_sha256=portable_voc.hash_file(Path(__file__)),results=report,
        scope="Three-level held-batch fitting on exposed questions. Closest paired seed stays in the same fold. "
        "Request-time features cannot see correction output or judge. All selected attempts are paid, including rejected "
        "alternatives. Optional judge charges both orientations and both styles on executed disputes. Draft confidence "
        "assumes integrated capture of existing logits. No new end-to-end timing or independent validation.")
    tmp.write_text(json.dumps(receipt,indent=2)+"\n")
    tmp.replace(output)
    print(json.dumps({k:v["by_seed"] for k,v in report.items()},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
