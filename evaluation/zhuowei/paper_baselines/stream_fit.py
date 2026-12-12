"""Fit the local five-policy v60 stream bundle using separately selected MATH development questions.

Traces contain problem_id, seed, x[n,134], newline[n], decoded token pieces[n],
full_answer, full_correct, and probes mapping prefix depth to {answer, correct}.
A feature at depth t uses only the t answer tokens already generated.
"""
import hashlib
import re

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .stream_rules import PRICE_BELT, PRICE_OS, SCALE_TOKENS, THRESHOLD_TERMINATOR, probability, head_value, scores


GRID = [0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 0.99, 1.01]
CALIBRATED = ("lynx", "thought_calibration")


def split_ids(ids):
    """Question-level deterministic two-thirds training, one-third calibration."""
    ordered = sorted(set(ids), key=lambda q: hashlib.sha256(("voc-math-stream-v1/"+q).encode()).digest())
    n = len(ordered) * 2 // 3
    if n == 0 or n == len(ordered):
        raise ValueError("Need disjoint training and calibration questions")
    return ordered[:n], ordered[n:]


def probe_at(row, depth):
    probes = row["probes"]
    return probes[depth] if depth in probes else probes.get(str(depth))


def same_answer(a,b):
    return bool(a and b and re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b))


def final_seen(row):
    """Whether the eventual answer has occurred in the already emitted prefix."""
    answer = row["full_answer"]
    pieces = row["pieces"]
    seen = np.zeros(len(pieces), dtype=bool)
    if not answer:
        return seen
    norm = re.sub(r"\s+", "", answer)
    pattern = re.compile(r"(?<![A-Za-z0-9.])" + re.escape(norm) + r"(?![A-Za-z0-9.])")
    prefix = ""
    for t,piece in enumerate(pieces):
        if pattern.search(prefix):
            seen[t:] = True
            break
        prefix += re.sub(r"\s+", "", piece)
    return seen


def fit_linear(x,y, *, logistic):
    x = np.asarray(x)
    y = np.asarray(y,dtype=float)
    if not len(y) or len(x) != len(y):
        raise ValueError("No usable training labels or mismatched feature/label counts")
    if logistic and len(np.unique(y)) == 1:
        p = (float(y.sum())+0.5)/(len(y)+1)
        return {"coef":[0.]*x.shape[1], "intercept":float(np.log(p/(1-p)))}
    estimator = LogisticRegression(C=0.05,solver="lbfgs",max_iter=500) if logistic else Ridge(alpha=20)
    estimator.fit(x,y)
    return {"coef":np.ravel(estimator.coef_).tolist(), "intercept":float(np.ravel(estimator.intercept_)[0])}


def fit_heads(rows):
    """Fit without touching calibration or holdout outcomes. Returns JSON-compatible frozen coefficients."""
    if not rows or len({(r["problem_id"],r["seed"]) for r in rows}) != len(rows):
        raise ValueError("Need distinct training question/seed rows")
    features = [np.asarray(r["x"],dtype=float) for r in rows]
    for x,r in zip(features,rows):
        if x.ndim!=2 or x.shape[1]!=134 or not np.isfinite(x).all() or len(x)!=len(r["pieces"]) or len(x)!=len(r["newline"]):
            raise ValueError("Each trajectory must have 134 causal features and one text/boundary record per depth")
    all_x=np.concatenate(features)
    mean,scale=all_x.mean(0),all_x.std(0)
    scale[scale < 1e-6]=1
    zs=[(x-mean)/scale for x in features]
    z_all=np.concatenate(zs)
    observed_x, correct, same = [],[],[]
    for r,z in zip(rows,zs):
        for position,p in sorted(r["probes"].items(), key=lambda item:int(item[0])):
            t=int(position)
            if 0<=t<len(z):
                observed_x.append(z[t])
                correct.append(bool(p["correct"]))
                same.append(same_answer(p["answer"],r["full_answer"]))
    if not observed_x:
        raise ValueError("Need measured forced-exit training answers")
    now=fit_linear(observed_x,correct,logistic=True)
    full=fit_linear(z_all,np.repeat([bool(r["full_correct"]) for r in rows],[len(z) for z in zs]),logistic=True)
    # Residual target is the number of answer-stream tokens still to be generated.
    remaining=np.concatenate([(len(z)-np.arange(len(z)))/SCALE_TOKENS for z in zs])
    rem_head=fit_linear(z_all,remaining,logistic=False)
    same_head=fit_linear(observed_x,same,logistic=True)
    seen_head=fit_linear(z_all,np.concatenate([final_seen(r) for r in rows]),logistic=True)
    # Fitted Q iteration on successive newline checkpoints under a fixed token price.
    here,successor,terminal,dist=[],[],[],[]
    for r,z in zip(rows,zs):
        idx=np.flatnonzero(r["newline"])
        for i,t in enumerate(idx):
            nxt=int(idx[i+1]) if i+1<len(idx) else len(z)
            here.append(z[t])
            successor.append(z[nxt] if nxt<len(z) else z[t])
            terminal.append(float(r["full_correct"]) if nxt==len(z) else np.nan)
            dist.append((nxt-t)/SCALE_TOKENS)
    if not here:
        raise ValueError("OS-Pruner needs actual newline transitions")
    h,nxt=np.asarray(here), np.asarray(successor)
    value=np.asarray(terminal)
    gaps=PRICE_OS*np.asarray(dist)
    q_continue=probability(full,nxt)
    q_stop=probability(now,nxt)
    for _ in range(8):
        next_value=np.where(np.isfinite(value),value,np.maximum(q_stop,q_continue))
        q=fit_linear(h,next_value-gaps,logistic=False)
        q_continue=np.clip(head_value(q,nxt),-1,1)
    return {
        "format":"voc-math-local-stream-v1", "mean":mean.tolist(),"scale":scale.tolist(),
        "heads":{"correct_now":now,"correct_end":full,"remaining_over_1024":rem_head,
                 "same_as_end":same_head,"final_seen":seen_head,"continue_q":q},
        "thresholds":{"terminator":THRESHOLD_TERMINATOR,"belt":0.0,"os_pruner":0.0},
        "belt_price":PRICE_BELT,"os_price":PRICE_OS,"token_scale":SCALE_TOKENS,
        "training_ids":sorted({r["problem_id"] for r in rows}), "training_pairs":len(rows),
        "feature_rows":len(all_x),"training_probe_rows":len(correct),
        "training_positive_counts":{"correct_now":int(sum(correct)),"same_as_end":int(sum(same)),
                                   "seen_final":int(sum(final_seen(r).sum() for r in rows)),
                                   "terminal_correct_pairs":int(sum(bool(r["full_correct"]) for r in rows))},
    }


def stopping_candidates(model,row):
    """Earliest selected depth per candidate threshold, or full trajectory length."""
    n=len(row["x"])
    decisions={}
    for method in CALIBRATED:
        values=scores(model,method,row["x"])
        allowed=np.asarray(row["newline"],dtype=bool) if method=="lynx" else np.ones(n,dtype=bool)
        depths=[]
        for threshold in GRID:
            hits=np.flatnonzero(allowed & (values>=threshold))
            depths.append(int(hits[0]) if hits.size else n)
        decisions[method]=depths
    return decisions


def calibration_probe_depths(model,row):
    """A set of *real* extra forced answers required to score the candidate thresholds."""
    n=len(row["x"])
    choices=stopping_candidates(model,row)
    return sorted({t for v in choices.values() for t in v if t<n and probe_at(row,t) is None})


def calibrate(model,rows):
    """Select by mean saved answer steps under a preregistered empirical harm limit."""
    calibration_ids={r["problem_id"] for r in rows}
    if not rows or calibration_ids.intersection(model["training_ids"]):
        raise ValueError("Calibration questions must be present and disjoint from training")
    choices=[stopping_candidates(model,r) for r in rows]
    calibration={}
    for method in CALIBRATED:
        alpha=0.05 if method=="lynx" else 0.10
        denominator=sum(bool(r["full_correct"]) for r in rows) if method=="lynx" else len(rows)
        stats=[]
        for i,threshold in enumerate(GRID):
            harmful, exits, saved=0,0,0
            for r,c in zip(rows,choices):
                t,n=c[method][i],len(r["x"])
                if t==n:
                    continue
                p=probe_at(r,t)
                if p is None:
                    raise ValueError(f"Missing actual forced readout for {r['problem_id']}/{r['seed']} at depth {t}")
                exits+=1
                saved+=n-t
                if method=="lynx":
                    harmful+=bool(r["full_correct"] and not p["correct"])
                else:
                    harmful+=not same_answer(p["answer"],r["full_answer"])
            stats.append(dict(threshold=threshold,harmful=int(harmful),exits=exits,saved_answer_steps=saved))
        eligible=[s for s in stats if (denominator>0 and s["harmful"]/denominator<=alpha) or s["exits"]==0]
        best=max(eligible,key=lambda s:(s["saved_answer_steps"],s["threshold"]))
        model["thresholds"][method]=best["threshold"]
        calibration[method]=dict(risk_limit=alpha,denominator=denominator,selected=best,grid=stats)
    model["calibration_ids"]=sorted(calibration_ids)
    model["calibration_pairs"]=len(rows)
    model["calibration"]=calibration
    return model
