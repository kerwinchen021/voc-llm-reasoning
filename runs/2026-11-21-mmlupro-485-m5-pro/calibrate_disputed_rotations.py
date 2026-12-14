"""Compare the first k paid trace readouts and cross-fit their letter-position offsets."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

from combine_native_rotation_evidence import centered
from fit_science_trace_readout import folds, stats, train_weights
from fuse_short_entry_answers import aligned
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer

CONFIGS = [(0, False), *product(range(1, 5), (False, True))]


def data(folder):
    a = read(folder / "disputed-trace/AUDIT.json")
    pr = checked_batch(folder / "disputed-trace/REGISTRATION.json", a["registration"])
    pairs = checked_batch(folder / "paired/AUDIT.json", pr["training"])
    design = read(folder / "REGISTRATION.json")
    assert hash_file(folder / "train.jsonl") == design["roster"]
    source = {q["id"]: q for q in map(json.loads, (folder / "train.jsonl").read_text().splitlines())}
    rows = []
    for name, digest in pairs["receipts"].items():
        early = checked_batch(folder / name, digest)["arms"]["early"]["rows"]
        bn = Path(name).name
        review = checked_batch(folder / "disputed-trace" / bn, a["receipts"][bn])
        assert review["registration"] == a["registration"] and review["source"] == digest
        for k, e in early.items():
            draws = review["draws"].get(k, [])
            native = e["native"]
            letters = aligned(e["entry"])
            eligible = int(letters.argmax()) != native["readout"]["choice"]
            assert eligible == bool(draws)
            q = source[k]
            y = [grade_answer(r"\boxed{" + v + "}", q["answer"], q["grader"]).correct for v in options(q["question"])]
            assert sum(y) == 1
            for j, d in enumerate(draws):
                assert d["order"] == [(i + j) % 4 for i in range(4)] and d["generated"] == 1
            rows.append(dict(id=k, seed=native["seed"], gold=y.index(True), base=e["i"], gen=e["gen"], total=e["total"],
                draws=draws, control=None, x=np.column_stack([np.eye(4)[e["i"]], centered(native["readout"]["scores"]), letters])))
    assert len(rows) == 120 and len(set((r["seed"], r["id"]) for r in rows)) == 120
    return rows


def configure(rows, config, bias):
    count, debias = config
    new = []
    for row in rows:
        r = row.copy()
        ds = r["draws"][:count]
        if ds:
            x = [((d["logits"] - bias) if debias else np.array(d["logits"]))[np.argsort(d["order"])] for d in ds]
            r["x"] = np.column_stack([r["x"], centered(np.mean(x, axis=0))])
            r["gen"] += len(ds)
            r["total"] += sum(d["submitted"] + d["generated"] for d in ds)
        new.append(r)
    return new


def fit(train, config):
    if not config[0]:
        return np.zeros(4), np.zeros(4)
    eligible = [r for r in train if r["draws"]]
    xs = np.array([[d["logits"] for d in r["draws"]] for r in eligible])
    # Each eligible trace supplies each option in each slot once.
    bias = (xs - xs.mean(axis=2, keepdims=True)).mean(axis=(0, 1))
    return bias, train_weights(configure(eligible, config, bias), 4)


def predict(train, test, config):
    bias, w = fit(train, config)
    applied = configure(test, config, bias)
    return [(r, int(np.argmax(r["x"] @ w)) if config[0] and r["draws"] else r["base"]) for r in applied]


def report(pairs):
    return stats([r for r, _ in pairs], [i for _, i in pairs])


def evaluate(rows, parts):
    groups = folds(rows, parts)
    scores = {}
    for c in CONFIGS:
        predictions = []
        for fold in range(parts):
            train = [r for r in rows if groups[r["id"]] != fold]
            test = [r for r in rows if groups[r["id"]] == fold]
            predictions.extend(predict(train, test, c))
        scores[c] = report(predictions)
    def rank(c):
        both = scores[c].values()
        return min(s["correct"]-s["early"] for s in both), sum(s["correct"] for s in both), -sum(s["total"] for s in both)
    return max(CONFIGS, key=rank), scores


def run(root):
    src = root / "short-option-rotation-development/mmlu-transfer/science-training/sciq"
    rows = data(src)
    groups = folds(rows, 5)
    outer = []
    fold_configs = []
    for fold in range(5):
        train = [r for r in rows if groups[r["id"]] != fold]
        config, _ = evaluate(train, 4)
        outer.extend(predict(train, [r for r in rows if groups[r["id"]] == fold], config))
        fold_configs.append(config)
    frozen, results = evaluate(rows, 5)
    s = report(outer)
    assert results[4, False] == {int(k): {f:v for f,v in val.items() if f not in ("reviewed","component_seconds")}
                                 for k,val in read(src / "disputed-trace/AUDIT.json")["by_seed"].items()}
    bias, weights = fit(rows, frozen)
    eligible = bool(frozen[0] and all(r["correct"] > r["early"] for r in s.values()))
    position_bias, _ = fit(rows, (1, True))
    audit=dict(training_only=True, independent=False, runner=hash_file(Path(__file__)), reference=hash_file(src/"disputed-trace/AUDIT.json"),
        groups=groups, outer_configs=fold_configs, outer=s, configs={str(k): v for k,v in results.items()},
        selected=frozen, weights=weights.tolist(), bias=bias.tolist(), full_training_position_offsets=position_bias.tolist(),
        eligible_for_transfer=eligible, wall_seconds=None, decisions={f"{r['id']}/{r['seed']}":i for r,i in outer},
        rule="Source-only nested grouping by question. Select k=0..4 and optional position calibration in inner folds, maximizing worst seed gain, then pooled correct, then minimizing submitted+generated. Fit offset only on training traces with all four rotations. At decision time read only first k on disagreement. Full-source refit transferred only if both outer seeds improve. Bills replay physical calls; wall unmeasured.")
    atomic(src/"disputed-trace/ROTATIONS.json",audit)
    print("nested",s,"folds",fold_configs,"frozen",frozen,"eligible",eligible,"position offsets",position_bias)
    for c,v in results.items():
        print(c,[(r["correct"],r["total"]) for r in v.values()])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
