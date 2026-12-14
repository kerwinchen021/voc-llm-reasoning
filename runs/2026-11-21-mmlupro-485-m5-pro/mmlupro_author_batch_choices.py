"""Bound and test same-batch policy selection on the 96 exposed development questions."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_transfer_fit import features
from mmlupro_author_cap_development import ARMS, NAME as PARENT
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlu-author-dev-batch-policy-choices"
PRICES = (0., .125, .25, .5, 1., 2., 4., 8.)
PENALTIES = (4., 32.)


def score(choice,available):
    selected = available[np.arange(len(choice)),choice].sum(axis=0)
    base = available[:,0].sum(axis=0)
    gains = selected[:,0]-base[:,0]
    saving = 100*(1-selected[:,1]/base[:,1])
    return gains,saving,selected


def bound(available):
    batches,arms = len(available),len(ARMS)
    codes = np.arange(arms**batches,dtype=np.int32)
    base = available[:,0].sum(axis=0)
    totals = np.zeros((len(codes),2,2),dtype=np.int32)
    for group in range(batches):
        totals += available[group,(codes//arms**group)%arms,:,:2]
    gains = totals[:,:,0]-base[:,0]
    affordable = (totals[:,:,1]*2<=base[:,1]).all(axis=1)
    passing = affordable & (gains*1000>=8*batches).all(axis=1)
    best = int(np.argmax(np.where(affordable,gains.min(axis=1),-1000)))
    assert affordable[best]
    return dict(policies=len(codes),under_budget=int(affordable.sum()),passing=int(passing.sum()),
                best_joint_min_gain=int(gains[best].min()),correct=totals[best,:,0].tolist(),
                generated=totals[best,:,1].tolist(),
                one_best_policy=[ARMS[(best//arms**group)%arms] for group in range(batches)])


def fit_predict(x,target,train,test,penalty):
    obs = x[train]
    center,scale = obs.mean(axis=0),obs.std(axis=0)
    scale[scale<1e-9] = 1.
    x_train = ((obs-center)/scale).clip(-5.,5.)
    x_test = ((x[test]-center)/scale).clip(-5.,5.)
    y = target[train].reshape(len(train),-1)
    intercept = y.mean(axis=0)
    dual = np.linalg.solve(x_train@x_train.T+penalty*np.eye(len(train)),y-intercept)
    return (intercept+x_test@x_train.T@dual).reshape(len(test),*target.shape[1:])


def pick(prediction,price):
    # Use the less favorable seed for relative accuracy and the higher relative token demand.
    accuracies = prediction[:,:,:,0].clip(0.,8.)
    costs = prediction[:,:,:,1].clip(100.)
    gain = (accuracies-accuracies[:,[0],:]).min(axis=2)
    spending = (costs/costs[:,[0],:]).max(axis=2)
    return np.argmax(gain-price*spending,axis=1)


def held_batches(x,target):
    count = len(x)
    groups = np.arange(count)
    chosen = np.empty(count,dtype=int)
    details = {}
    for outer in groups:
        train = groups[groups!=outer]
        configurations = []
        for penalty in PENALTIES:
            inner = np.concatenate([fit_predict(x,target,train[train!=held],[held],penalty) for held in train])
            for price in PRICES:
                picks = pick(inner,price)
                gain,savings,_ = score(picks,target[train])
                configurations.append((min(savings)>=50.,min(gain),min(savings),price,penalty))
        eligible = [row for row in configurations if row[0]]
        if eligible:
            _,_,_,price,penalty = max(eligible)
            prediction = fit_predict(x,target,train,[outer],penalty)
            chosen[outer] = pick(prediction,price)[0]
            details[int(outer)] = dict(price=price,penalty=penalty,arm=ARMS[chosen[outer]])
        else:
            chosen[outer] = ARMS.index("native432")
            details[int(outer)] = dict(arm=ARMS[chosen[outer]],fallback="No inner-fold policy met the budget.")
    gains,saving,totals = score(chosen,target)
    return dict(choices=Counter(ARMS[row] for row in chosen),folds=details,
        correct=totals[:,0].tolist(),generated=totals[:,1].tolist(),submitted=totals[:,2].tolist(),
        gains=gains.tolist(),generated_saving_pct=saving.tolist(),passes=bool((gains>=1).all() and (saving>=50).all()))


def run(root):
    source = root/PARENT
    reference = source/"AUDIT.json"
    audit = read(reference)
    manifest = read(source/"manifest.json")
    assert (manifest["status"],manifest["states"],manifest["errors"]) == ("complete",192,0)
    assert audit["binding"] == manifest["binding"] and audit["batches"] == manifest["receipts"]
    roster = source/"cohort.jsonl"
    assert portable_voc.hash_file(roster) == audit["binding"]["roster_sha256"]
    rows = [json.loads(line) for line in roster.read_text().splitlines()]
    size = audit["binding"]["batch_size"]
    seeds = audit["binding"]["seeds"]
    X,Y = [],[]
    for g,offset in enumerate(range(0,len(rows),size)):
        batch = rows[offset:offset+size]
        question = [features(row) for row in batch]
        stats = np.asarray(question)
        X.append(np.r_[stats.mean(axis=0),stats.std(axis=0)])
        matrix = []
        for seed in seeds:
            name = f"{g:03d}-{seed}.json"
            receipt = checked_receipt(source/"batches"/name,audit["batches"][name])
            assert receipt["ids"] == [row["id"] for row in batch] and receipt["seed"] == seed
            matrix.append([(sum(row["correct"] for row in receipt["arms"][arm]["rows"]),
                            receipt["arms"][arm]["generated"],receipt["arms"][arm]["submitted"])
                           for arm in ARMS])
        Y.append(matrix)
    target = np.asarray(Y).transpose(0,2,1,3)
    theoretical, learned = bound(target),held_batches(np.asarray(X),target)
    report = dict(seeds=seeds,parent_sha256=portable_voc.hash_file(reference),
        runner_sha256=portable_voc.hash_file(Path(__file__)),oracle=theoretical,out_of_fold=learned,
        source_query_features="Same-routing across both seeds. Means and deviations of pre-inference question features.",
        scope="Development only. Choose one full live strategy per physical batch for both seeds. The oracle "
              "uses actual outcomes and is just a feasibility check. The learned assessment leaves out the "
              "entire two-seed batch and calibrates cost on the remaining inner folds. No new model runs or "
              "timing comparisons of the selected mixture.")
    output = root/NAME
    output.mkdir(exist_ok=True)
    path = output/"AUDIT.json"
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(report,indent=2)+"\n")
    stage.replace(path)
    print(json.dumps(dict(oracle=theoretical,out_of_fold={k:v for k,v in learned.items() if k!="folds"}),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
