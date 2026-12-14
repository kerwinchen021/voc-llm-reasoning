"""Fit an observable entry gate and a one-split post-draft action rule on measured branches."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np

from fit_first_state_evidence import mentions
from fit_short_repair_value import data
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import options
from portable_voc import hash_file
from run_short_draft_repair import prepare

ACTIONS = ("accept", "repair", "restart", "direct_original")


def entry(question):
    body = stem(question)
    choices = options(question)
    return [len(body.split()), len(mentions(body)), len(choices), max(map(len,choices))]


def dataset(root):
    groups, sources = prepare(root)
    questions = {}
    for batches in groups.values():
        for rows in batches.values():
            for q, _, _ in rows:
                x = entry(q["question"])
                assert questions.setdefault(q["id"],x) == x
    pools = data(root)
    for rows in pools.values():
        for r in rows:
            r["entry"] = questions[r["id"]]
            r["values"] = np.vstack((r["v"],r["control"]))
    return pools, sources


def test_masks(rows, name, inverse):
    x = np.asarray([r[name] for r in rows])
    ids = np.array([r["id"] for r in rows])
    seen = set()
    for col in range(x.shape[1]):
        for threshold in sorted(set(np.quantile(x[:,col],[.25,.5,.75]).tolist())):
            for flip in range(2 if inverse else 1):
                mask = (x[:,col] > threshold) if flip else (x[:,col] <= threshold)
                if min(len(set(ids[mask])),len(set(ids[~mask]))) < 6:
                    continue
                signature = mask.tobytes()
                if signature not in seen:
                    seen.add(signature)
                    yield (col, threshold, bool(flip)), mask


def train(rows, permit_direct):
    n = len(rows)
    v = np.array([r["values"] for r in rows])
    keys = sorted({(r["panel"],r["seed"]) for r in rows})
    group_masks = np.array([[(r["panel"],r["seed"]) == k for r in rows] for k in keys],dtype=float)
    controls = group_masks @ v[:,3]
    idx = np.arange(n)
    post = [(None,a,a,np.full(n,a)) for a in range(3)]
    for condition, mask in test_masks(rows,"x",False):
        for left,right in product(range(3),repeat=2):
            if left != right:
                post.append((condition,left,right,np.where(mask,left,right)))
    entry_rules = [(None,np.zeros(n,dtype=bool))]
    if permit_direct:
        entry_rules.extend(test_masks(rows,"entry",True))
    best = None
    for condition, direct in entry_rules:
        picks = np.stack([np.where(direct,3,p[3]) for p in post])
        values = v[idx[None,:],picks]
        scores = np.einsum("gn,pnk->pgk",group_masks,values)
        excess = np.maximum(0,2*scores[:,:,1]/controls[:,1]-1).max(axis=1)
        delta = (scores[:,:,0]-controls[:,0])/group_masks.sum(axis=1)
        complexity = np.array([int(condition is not None)+int(p[0] is not None) for p in post])
        ordering = np.lexsort((np.arange(len(post)),complexity,scores[:,:,2].sum(axis=1),
                               -delta.mean(axis=1),-delta.min(axis=1),excess))
        j = ordering[0]
        rank = (-excess[j],delta[j].min(),delta[j].mean(),-scores[j,:,2].sum(),-complexity[j])
        if best is None or rank > best[0]:
            best = rank, dict(entry=condition, post=post[j][0], left=post[j][1], right=post[j][2])
    return best[1]


def condition_met(x,rule):
    col,threshold,greater = rule
    return x[col]>threshold if greater else x[col]<=threshold


def score(rows, plan):
    reports = {}
    for r in rows:
        direct = plan["entry"] is not None and condition_met(r["entry"],plan["entry"])
        left = plan["post"] is None or condition_met(r["x"],plan["post"])
        action = 3 if direct else plan["left"] if left else plan["right"]
        if action == 1 and not r["allowed"]:
            action = 0
        h,g,t = map(int,r["values"][action])
        ch,cg,ct = map(int,r["control"])
        s = reports.setdefault(f'{r["panel"]}/{r["seed"]}',Counter())
        s.update(n=1,correct=h,generated=g,total=t,control_correct=ch,control_generated=cg,control_total=ct)
        s[ACTIONS[action]] += 1
        if direct:
            s["first_generation_avoided_at_entry"] += int(r["v"][0,1])
    return reports


def run(root):
    pools, sources = dataset(root)
    result = {}
    for group, rows in pools.items():
        trainrows = [r for name,rs in pools.items() if name != group for r in rs]
        assert {r["id"] for r in rows}.isdisjoint(r["id"] for r in trainrows)
        result[group] = {}
        for label, direct in (("after_draft",False),("entry_and_after",True)):
            plan = train(trainrows,direct)
            result[group][label] = dict(plan=plan,panels=score(rows,plan))
        print(group,[(s,x["correct"],x["generated"],x["direct_original"]) for s,x in result[group]["entry_and_after"]["panels"].items()])
    dest = root/"first-short-repair-development"
    atomic(dest/"ENTRY_SHORT_ROUTING.json",dict(source=hash_file(dest/"AUDIT.json"), prior=sources,
           runner=hash_file(Path(__file__)),independent=False,held_groups=result,actions=list(ACTIONS),
           scope="Old MMLU32, fresh MMLU32 and ARC30 are development groups. Hold out a whole group, keeping both seeds of each question together. Train a shallow policy to minimize the largest per-panel seed budget excess, then maximize minimum and mean accuracy gap, then minimize total tokens. Entry gate uses question word count, numeric mentions, option count and maximum option string length. After-draft rule uses only measured first-draft features. Direct Original70 incurs only its original bill. Restart incurs both complete bills. No live rebatching or deployed wall measurement."))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
