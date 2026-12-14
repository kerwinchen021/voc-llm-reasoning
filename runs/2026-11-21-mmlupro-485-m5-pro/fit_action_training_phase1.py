"""Fit a paired, five-head question-level policy for the three staged alternatives."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from mathbench_transfer_fit import features
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
import portable_voc

ARMS = ("original70", "short_vote", "visible96")
SEEDS = (103303, 103307)
PRICES = (0., .1, .25, .5, 1., 2.)
PAIRS = tuple(combinations(range(len(ARMS)), 2))


def arc_data(root):
    source = root / "arc-original-action-at-gate/MULTI_ACTION_BOUND.json"
    audit = read(source)
    positions = [audit["actions"].index(a) for a in ARMS]
    src = root / "arc-author-train-numeric-development"
    rows = []
    for panel, info in read(src / "AUDIT.json")["panels"].items():
        roster = src / info["file"]
        assert portable_voc.hash_file(roster) == info["roster_sha256"]
        for line in roster.read_text().splitlines():
            row = json.loads(line)
            values = [[audit["case_values"][panel][str(s)][row["id"]][a] for a in positions] for s in SEEDS]
            rows.append((row, values, panel))
    return rows, portable_voc.hash_file(source)


def batch_values(batch):
    by_arm = []
    for arm in ARMS:
        b = batch["arms"][arm]
        rows = []
        fallback = {r["problem_id"]: r for r in (b.get("fallback") or {"rows":[]})["rows"]}
        for q, r in zip(batch["ids"], b["rows"], strict=True):
            assert r.get("id", r.get("problem_id")) == q and r["seed"] == batch["seed"]
            if arm == "original70":
                gen, sub = r["output_tokens"], r["input_tokens_submitted"]
            elif arm == "short_vote":
                gen = sum(d["gen"] for d in r["draws"])
                sub = sum(d["sub"] for d in r["draws"])
                assert (q in fallback) == (r["action"] == "original_tiebreak")
                if q in fallback:
                    gen += fallback[q]["output_tokens"]
                    sub += fallback[q]["input_tokens_submitted"]
            else:
                gen, sub = r["generated"], r["submitted"]
            assert gen > 0 and sub > 0 and r["correct"] in (0, 1)
            rows.append((int(r["correct"]), gen, gen+sub))
        assert sum(v[1] for v in rows) == b["generated"] and sum(v[2]-v[1] for v in rows) == b["submitted"]
        by_arm.append(rows)
    return np.asarray(by_arm).transpose(1, 0, 2)


def phase1_data(study, outputs):
    audit = read(outputs / "AUDIT.json")
    manifest = read(outputs / "manifest.json")
    assert manifest["status"] == "complete" and audit["receipts"] == manifest["receipts"]
    assert not audit["cpu_smoke"] and audit["binding"]["device"] == "cuda"
    assert manifest["binding"] == audit["binding"] and audit["binding"]["q"] == portable_voc.Q_SHA
    assert tuple(audit["arms"]) == ARMS and len(audit["receipts"]) == manifest["target"] == 32
    roster = study / "cohort.jsonl"
    assert portable_voc.hash_file(roster) == audit["binding"]["roster"] == read(study/"AUDIT.json")["roster_sha256"]
    samples = {}
    for name, digest in audit["receipts"].items():
        batch = checked_batch(outputs / "batches" / name, digest)
        assert batch["binding"] == audit["binding"]
        for key, values in zip(batch["ids"], batch_values(batch), strict=True):
            group = key, batch["seed"]
            assert group not in samples
            samples[group] = values
    records = [json.loads(line) for line in roster.read_text().splitlines()]
    assert len(samples) == 256 and len({r["id"] for r in records}) == 128
    return [(r, [samples[r["id"], s] for s in SEEDS], "MMLU") for r in records], portable_voc.hash_file(outputs/"AUDIT.json")


def folds(ids, count, salt):
    order = sorted(range(len(ids)), key=lambda i:sha256(f"{salt}:{ids[i]}".encode()).digest())
    ranks = np.empty(len(ids), dtype=int)
    ranks[order] = np.arange(len(ids)) % count
    return ranks


def fit(x, v, train, price):
    # The paired target for one question is the mean difference in utility on
    # its two matched seeds. Cap precision to avoid treating equality as certainty.
    scaler = StandardScaler().fit(x[train])
    design = np.column_stack([np.ones(len(train)), scaler.transform(x[train])])
    u = v[train, ..., 0] - price * v[train, ..., 1] / 1024
    rows, means, precisions = [], [], []
    for a, b in PAIRS:
        delta = u[:, :, a] - u[:, :, b]
        coeff = np.zeros(len(ARMS))
        coeff[[a,b]] = [1, -1]
        rows.append((coeff[None,:,None] * design[:,None,:]).reshape(len(train), -1))
        means.append(delta.mean(axis=1))
        se = delta.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
        precisions.append(1 / (.25 + se**2))
    d, y, w = np.vstack(rows), np.concatenate(means), np.concatenate(precisions)
    heads = []
    for j in range(5):
        rng = np.random.default_rng(7301+j)
        multiplicity = np.bincount(rng.integers(len(train), size=len(train)), minlength=len(train))
        weights = w * np.tile(multiplicity, len(PAIRS))
        gram = d.T @ (d*weights[:,None])
        gram.flat[::len(gram)+1] += 20.
        heads.append(np.linalg.solve(gram, d.T @ (weights*y)).reshape(len(ARMS), -1))
    return dict(price=price, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), heads=np.asarray(heads).tolist())


def choose(model, x):
    design = np.column_stack([np.ones(len(x)), (x-np.asarray(model["mean"]))/model["scale"]])
    # Each score already includes the training price and uses the same token units.
    return (design @ np.mean(model["heads"], axis=0).T).argmax(axis=1)


def metrics(v, action):
    selected = v[np.arange(len(v)), :, action]
    ctrl = v[:,:,0]
    return {s: dict(n=len(v), correct=int(a[0]), gen=int(a[1]), total=int(a[2]),
                    control_correct=int(b[0]), control_gen=int(b[1]), control_total=int(b[2]))
            for s, a, b in zip(SEEDS, selected.sum(axis=0), ctrl.sum(axis=0), strict=True)}


def tune(x, v, ids, train):
    fold = folds(ids[train], 4, "inner")
    choices = {p: np.empty(len(train), dtype=int) for p in PRICES}
    for k in range(4):
        for p in PRICES:
            model = fit(x, v, train[fold!=k], p)
            choices[p][fold==k] = choose(model, x[train[fold==k]])
    choices["visible96"] = np.full(len(train), ARMS.index("visible96"))
    candidates = []
    for key, picked in choices.items():
        scores = metrics(v[train], picked).values()
        overshoot = max(max(0., 2*s["gen"]/s["control_gen"]-1) for s in scores)
        rank = (-overshoot, min(s["correct"]-s["control_correct"] for s in scores),
                sum(s["correct"] for s in scores), -sum(s["total"] for s in scores))
        candidates.append((key, rank))
    return max(candidates, key=lambda item:item[1])[0]


def run(data, digest, output, transfer=None):
    ids = np.asarray([r["id"] for r,_,_ in data])
    assert len(set(ids)) == len(ids)
    x = np.asarray([features(dict(question=r["question"], category=r["category"])) for r,_,_ in data])
    v = np.asarray([vals for _,vals,_ in data], dtype=float)
    panels = np.asarray([p for _,_,p in data])
    assert v.shape == (len(ids), 2, 3, 3)
    ix = np.arange(len(ids))
    outer = folds(ids, 5, "outer")
    picked = np.zeros(len(ids), dtype=int)
    ledger = {}
    for fold in range(5):
        train, test = ix[outer!=fold], ix[outer==fold]
        price = tune(x, v, ids, train)
        picked[test] = 2 if price == "visible96" else choose(fit(x,v,train,price), x[test])
        for i in test:
            ledger[ids[i]] = dict(fold=fold, price=price, action=ARMS[picked[i]])
    final_price = tune(x, v, ids, ix)
    deploy = dict(fixed="visible96") if final_price == "visible96" else fit(x,v,ix,final_price)
    report = dict(independent=False, arms=ARMS, by_seed=metrics(v,picked), by_panel={p:metrics(v[panels==p],picked[panels==p]) for p in set(panels)},
                  folds=ledger, refit=deploy, source_sha256=digest, runner_sha256=portable_voc.hash_file(Path(__file__)),
                  scope="Question-grouped nested five-fold development evaluation of complete measured actions; both seeds held out together. Inner folds choose utility price under each seed's aggregate generation budget. Five question-bootstrap heads regress paired utility differences, precision weight 1/(0.25+SE^2). Average utilities select action. Totals include all submitted inputs. Archived branch replay, no end-to-end timing.")
    if transfer is not None:
        held, held_digest = transfer
        assert set(ids).isdisjoint(r["id"] for r,_,_ in held)
        hx = np.asarray([features(dict(question=r["question"], category=r["category"])) for r,_,_ in held])
        hv = np.asarray([vals for _,vals,_ in held], dtype=float)
        hg = np.asarray([p for _,_,p in held])
        actions = np.full(len(held), 2) if "fixed" in deploy else choose(deploy, hx)
        report["arc_development_transfer"] = dict(source_sha256=held_digest, by_seed=metrics(hv, actions),
            by_panel={p:metrics(hv[hg==p], actions[hg==p]) for p in sorted(set(hg))},
            choices={r["id"]:ARMS[a] for (r,_,_),a in zip(held, actions, strict=True)})
    atomic(output, report)
    print(report["by_seed"], Counter(ARMS[a] for a in picked), "refit",final_price)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--completed-phase1",type=Path)
    args=p.parse_args()
    if args.completed_phase1:
        dataset, digest = phase1_data(args.root/"mmlu-next-action-training",args.completed_phase1)
        output = args.completed_phase1/"PAIRED_ACTION_Q.json"
    else:
        dataset, digest = arc_data(args.root)
        output = args.root/"arc-original-action-at-gate/PHASE1_PAIRED_ACTION_Q.json"
    run(dataset,digest,output,arc_data(args.root) if args.completed_phase1 else None)
