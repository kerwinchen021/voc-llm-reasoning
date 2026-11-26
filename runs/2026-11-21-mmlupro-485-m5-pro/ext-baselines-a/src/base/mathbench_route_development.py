"""Replay question-only and paid-prefix routing with both seeds held out together."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.linalg import solve


NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
CHOICES = re.compile(r" Answer choices are (.+?)\. Give the numerical value\.?$")
TERM_GROUPS = (
    r"percent|probability|ratio|fraction", r"derive|prove|simplif|estim",
    r"cost|price|dollar|discount|interest", r"area|volume|length|angle|perimeter",
    r"equation|function|derivative|integral|sequence", r"speed|rate|time|distance",
    r"sum|product|difference|average|mean|median", r"degree|vector|matrix|triangle",
    r"integer|least|greatest|positive|negative", r"graph|figure|diagram|shown",
)


def get_number(text):
    match = re.fullmatch(r"\s*\\boxed\{\s*(" + NUMBER + r")\s*\}\s*", text)
    return float(match[1]) if match else None


def question_features(row):
    q = row["question"]
    choice = CHOICES.search(q)
    body = q[:choice.start()] if choice else q
    numbers = re.findall(NUMBER, body)
    options = [float(n) for n in re.findall(NUMBER, choice[1])] if choice else []
    magnitudes = [np.log1p(abs(float(n))) for n in numbers]
    counts = [
        np.log1p(len(body)), len(body.split()), len(numbers), len(set(numbers)),
        len(options), len(set(options)), body.count("$"), body.count("\\"),
        body.count("?"), body.count("="), body.count(","), len(re.findall("[()+*/^]", body)),
        sum(n.startswith("-") for n in numbers), sum("." in n for n in numbers),
        max(magnitudes, default=0), np.mean(magnitudes) if magnitudes else 0,
        float(row["author_format"] == "free_response"),
    ]
    counts.extend(bool(re.search(pattern, body, re.I)) for pattern in TERM_GROUPS)
    return np.array(counts, dtype=float), options


def prefix_features(row, options):
    answer = row.get("answer") or {}
    reasoning = (row["state"].get("text") or "") + "\n" + (answer.get("text") or "")
    n = get_number(row["accepted"])
    ledger = row["ledger"]
    return [
        *(row["route"] == route for route in ("stop", "repair", "normalize", "verify", "restart", "fallback")),
        *(ledger.get(step, 0) for step in ("prefix", "answer", "repair", "restart")),
        answer.get("finish_reason") == "eos", n is None,
        any(np.isclose(n, x, rtol=1e-8, atol=1e-8) for x in options) if n is not None else False,
        reasoning.count("\\boxed"), reasoning.count("="),
        len(re.findall(r"\b(?:wait|but|however|check|mistake|correct)\b", reasoning, re.I)),
    ]


def fit_ridge(train, test, target, penalty):
    scale = np.maximum(train.std(axis=0), 1e-7)
    center = train.mean(axis=0)
    design = np.column_stack((np.ones(len(train)), (train-center)/scale))
    holdout = np.column_stack((np.ones(len(test)), (test-center)/scale))
    regularization = np.eye(design.shape[1]) * penalty
    regularization[0, 0] = 0
    coef = solve(design.T @ design + regularization, design.T @ target, assume_a="pos")
    return holdout @ coef


def read_inputs(cohort, runs):
    records = list(map(json.loads, cohort.read_text().splitlines()))
    ids = [r["id"] for r in records]
    audit = json.loads((runs/"AUDIT.json").read_text())
    pairs = {}
    for path in sorted((runs/"batches").glob("*.json")):
        if sha256(path.read_bytes()).hexdigest() != audit["batches"][path.name]:
            raise ValueError(f"Batch changed after independent grading: {path.name}")
        batch = json.loads(path.read_text())
        for q,a,b in zip(batch["ids"], batch["arms"]["original70"]["rows"],
                         batch["arms"]["v60"]["rows"], strict=True):
            key = (q,batch["seed"])
            assert key not in pairs and (a["problem_id"], b["problem_id"]) == (q,q)
            pairs[key] = (a,b)
    seeds = sorted(map(int, audit["by_seed"]))
    assert len(pairs) == len(ids)*len(seeds) == 514
    counts = np.array([[[pairs[q,s][a]["correct"] for a in range(2)]
                        for s in seeds] for q in ids], dtype=int)
    costs = np.array([[[pairs[q,s][a]["output_tokens"] for a in range(2)]
                       for s in seeds] for q in ids], dtype=int)
    for i, seed in enumerate(seeds):
        for j, arm in enumerate(("original70", "v60")):
            verified = audit["by_seed"][str(seed)][arm]
            assert counts[:,i,j].sum() == verified["correct"]
            assert round(verified["generated_per_question"]*len(ids)) == costs[:,i,j].sum()
    return records, seeds, pairs, counts, costs


def metrics(pick, counts, costs, seeds, observe_prefix):
    baseline = counts[:,:,0].sum(axis=0)
    hit = np.where(pick, counts[:,:,0], counts[:,:,1]).sum(axis=0)
    gen = np.where(pick, costs[:,:,0], costs[:,:,1])
    if observe_prefix:
        gen += pick * costs[:,:,1]
    saving = 100*(1-gen.sum(axis=0)/costs[:,:,0].sum(axis=0))
    delta = 100*(hit-baseline)/len(counts)
    return {
        "original70_count": dict(zip(seeds, pick.sum(axis=0).tolist())),
        "correct": dict(zip(seeds, hit.tolist())),
        "delta_pp": dict(zip(seeds, delta.tolist())),
        "generated_saving_pct": dict(zip(seeds, saving.tolist())),
        "passes_both_seeds": bool(np.all(delta>=.1) and np.all(saving>=50)),
    }


def oof_scores(X, counts, costs, fold, observe_prefix, penalty):
    y = counts[:,:,0]-counts[:,:,1]
    incremental = costs[:,:,0] if observe_prefix else costs[:,:,0]-costs[:,:,1]
    observations = np.column_stack([y.flatten(), incremental.flatten()])
    scores = np.zeros_like(y, dtype=float)
    for f in sorted(set(fold)):
        keep = fold != f
        train = X[keep].reshape(-1, X.shape[-1])
        test = X[~keep].reshape(-1, X.shape[-1])
        pred = fit_ridge(train, test, observations.reshape(y.shape+(2,))[keep].reshape(-1,2), penalty)
        scores[~keep] = (pred[:,0]/np.maximum(100,pred[:,1])).reshape(-1, y.shape[1])
    return scores


def run(cohort, runs):
    records, seeds, pairs, counts, costs = read_inputs(cohort, runs)
    question = [question_features(row) for row in records]
    X = np.repeat(np.stack([x for x,_ in question])[:,None,:], len(seeds), axis=1)
    P = np.array([[prefix_features(pairs[row["id"],s][1], question[i][1])
                   for s in seeds] for i,row in enumerate(records)])
    fold = np.array([int(sha256(r["id"].encode()).hexdigest()[:8],16)%5 for r in records])
    fractions = [0., .05, .10, .15, .20, .25, .30, .40, .50]
    result = {"questions": len(records), "question_grouped_folds": np.bincount(fold).tolist(),
              "scope": "Development replay. Any future deployed mixed-route speed and input costs require new measurements.",
              "arming": "Each fold scores held-out questions with coefficients fitted on the other four. Fixed routing shares rank held-out members within each fold based on predicted gain per generated token. Paid routing charges all v60 tokens before Original70 fallback.",
              "question_only": {}, "paid_v60": {}, "stage_rules": {}}
    for name, design, observed in [("question_only", X, False), ("paid_v60", np.concatenate((X,P),axis=2), True)]:
        for penalty in (12, 50, 150):
            score = oof_scores(design, counts, costs, fold, observed, penalty)
            for share in fractions:
                picks = np.zeros_like(score, dtype=bool)
                for f in sorted(set(fold)):
                    members = np.flatnonzero(fold == f)
                    keep = round(len(members)*share)
                    for i in range(len(seeds)):
                        best = np.argsort(-score[members,i], kind="stable")[:keep]
                        picks[members[best],i] = True
                result[name][f"{penalty}|{share:.2f}"] = metrics(picks,counts,costs,seeds,observed)
    for stages in ("middle", "middle_knowledge", "middle|middle_knowledge", "high", "college"):
        flags = np.isin([r["stage"] for r in records],stages.split("|"))
        pick = np.repeat(flags[:,None],len(seeds),axis=1)
        result["stage_rules"][stages] = metrics(pick,counts,costs,seeds,False)
    path = runs/"GROUPED_ROUTE_DEVELOPMENT.json"
    path.write_text(json.dumps(result, indent=2)+"\n")
    for name in ("question_only","paid_v60","stage_rules"):
        valid = [(k,v) for k,v in result[name].items() if min(v["generated_saving_pct"].values())>=50]
        best = max(valid,key=lambda pair:min(pair[1]["delta_pp"].values()),default=None)
        print(name, "50% feasible settings", len(valid), "best", best)
    return path


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))

