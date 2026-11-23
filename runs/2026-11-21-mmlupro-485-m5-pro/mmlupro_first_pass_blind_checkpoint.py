"""Choose whether to finish a cheap draft or switch solvers before paying for readout."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_first_pass_blind import NAME as BASE, archived_rows, cost, historical, score_existing
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_near_cap_headroom import bounded_accuracy
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_two_stage_correction import text_evidence
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-first-pass-blind-checkpoint-development"
LABELS = ("read_blind_at_112", "finish_blind_at_224", "start_native_448")
PRICES = (0., .000025, .00005, .0001, .0002, .0004, .0008, .0016, .0032, .0064)


def build(root):
    _, questions, _, batches = controls(root, "477")
    receipts, stamps = historical(root)
    first = read(root / "mmlupro-477-full-batch-development" / "AUDIT.json")
    near = root / NEAR / "AUDIT.json"
    known = read(near)
    stamps[str(near.relative_to(root))] = portable_voc.hash_file(near)
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path) == known["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    blocks, folds, seen = [], {}, set()
    for name, ids, seed, short, base, old in batches:
        blind = archived_rows(root, receipts, first, name, ids, seed, short)
        tagged = f"477/{name}"
        readouts = checked_batch(root / NEAR / tagged, known["batches"][tagged])
        assert (readouts["ids"], readouts["seed"]) == (ids, seed)
        native, native_cost = prefix_rows(base["rows"], 448, tokenizer), reconcile(base, tokenizer)
        fold = sha256(("draft-action-v1|" + name.split("-", 1)[0]).encode()).digest()[0] % 5
        for i, (qid, row, original, readout) in enumerate(zip(ids, blind, old["rows"],
                readouts["arms"]["448"]["rows"], strict=True)):
            assert (qid, seed) == (original["problem_id"], original["seed"])
            assert folds.setdefault(qid, fold) == fold and (qid, seed) not in seen
            seen.add((qid, seed))
            q = questions[qid]
            short_cost = cost(row, 112, q, tokenizer)
            long_cost = cost(row, 224, q, tokenizer)
            target = score_existing(native, i, q, tokenizer, readout, native_cost[i])
            draw = row["draw"]["token_ids"]
            paid = min(112, len(draw)), row["prompt_tokens"]
            assert paid[0] <= short_cost[1] and paid[1] <= short_cost[2]
            complete_box = row["profiles"]["112"]["direct_choice"]
            assert not complete_box or len(draw) <= 112
            prefix_text = tokenizer.decode(draw[:112], skip_special_tokens=True)
            novel = np.r_[features(q), text_evidence(prefix_text, complete_box), paid[0],
                          bool(complete_box), len(draw) > 112]
            ledger = (short_cost[:3], long_cost[:3], (target[0], target[1] + paid[0], target[2] + paid[1]))
            allowed = (True, len(draw) > 112, not bool(complete_box))
            control = original["correct"], original["output_tokens"], original["input_tokens_submitted"]
            blocks.append((novel, ledger, allowed, control, fold, seed))
    assert len(blocks) == len(seen) == 954
    ref = root / BASE / "AUDIT.json"
    fixed = read(ref)["by_seed"]
    stamps[str(ref.relative_to(root))] = portable_voc.hash_file(ref)
    outputs = tuple(map(np.asarray, zip(*blocks, strict=True)))
    _, ledger, _, _, _, seeds = outputs
    for seed in set(seeds):
        for slot, cap in enumerate((112, 224)):
            expected = fixed[str(seed)][f"blind_{cap}"]
            assert tuple(ledger[seeds == seed, slot].sum(axis=0)) == tuple(expected[k] for k in (
                "correct", "generated", "submitted"))
    return stamps, outputs


def run(root):
    sources, (design, ledger, eligible, original, folds, seeds) = build(root)
    groups = tuple(map(int, np.unique(folds)))
    indices = np.arange(len(design))

    @lru_cache(maxsize=None)
    def subset(kept):
        return indices[np.isin(folds, kept)]

    @lru_cache(maxsize=None)
    def forecast(learn, hold):
        training, test = subset(learn), subset(hold)
        expected = np.zeros((len(test), len(LABELS), 2))
        for slot in (1, 2):
            permitted = training[eligible[training, slot]]
            gain = ledger[permitted, slot, :2] - ledger[permitted, 0, :2]
            expected[:, slot] = fit_ridge(design[permitted], design[test], gain, 80.)
        return expected

    def choose(learn, hold, price):
        x = forecast(learn, hold)
        scores = x[:, :, 0] - price * x[:, :, 1]
        return np.argmax(np.where(eligible[subset(hold)], scores, -np.inf), axis=1)

    def stats(ids, actions):
        assert eligible[ids, actions].all()
        actual = ledger[ids, actions]
        result = {}
        for seed in sorted(set(seeds[ids])):
            members = seeds[ids] == seed
            hit, gen, submitted = map(int, actual[members].sum(axis=0))
            ref, ref_gen, ref_in = map(int, original[ids[members]].sum(axis=0))
            n = int(members.sum())
            result[int(seed)] = dict(n=n, correct=hit, original_correct=ref, delta_pp=100 * (hit - ref) / n,
                generated=gen, submitted=submitted, generated_saving_pct=100 * (1 - gen / ref_gen),
                total_saving_pct=100 * (1 - (gen + submitted) / (ref_gen + ref_in)),
                passes=1000 * (hit - ref) >= n and 2 * gen <= ref_gen,
                actions=dict(zip(LABELS, np.bincount(actions[members], minlength=len(LABELS)).tolist(), strict=True)))
        return result

    adopted, settings = np.zeros(len(design), dtype=int), {}
    for group in groups:
        train = tuple(f for f in groups if f != group)
        selected = subset(train)
        candidates = []
        for price in PRICES:
            inner = np.zeros(len(design), dtype=int)
            for held in train:
                left = tuple(f for f in train if f != held)
                inner[subset((held,))] = choose(left, (held,), price)
            report = stats(selected, inner[selected])
            if all(row["generated_saving_pct"] >= 50 for row in report.values()):
                rank = tuple(min(row[k] for row in report.values()) for k in
                             ("delta_pp", "total_saving_pct", "generated_saving_pct"))
                candidates.append((rank, price))
        if candidates:
            price = max(candidates, key=lambda x: x[0])[1]
            adopted[subset((group,))] = choose(train, (group,), price)
            settings[group] = price
        else:
            settings[group] = None
    results = stats(indices, adopted)
    bounds = {}
    for seed in sorted(set(seeds)):
        rows = seeds == seed
        bounds[int(seed)] = bounded_accuracy(ledger[rows], eligible[rows], int(original[rows, 1].sum()) // 2)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    target = folder / "AUDIT.next"
    target.write_text(json.dumps(dict(results=results, prices=settings, hindsight=bounds, sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Exposed 477 development panel. At the initial 112-token checkpoint the policy sees only "
              "the visible draft, any completed box, and the actual token counts. It does not see the "
              "optional numerical readout before choosing. A fresh native solve pays the short prefix "
              "and its initial input; continuing the same blind draw pays one prefill. Core actions "
              "were measured separately. Prices are nested by shared question and physical batch fold."),
        indent=2) + "\n")
    target.replace(folder / "AUDIT.json")
    for seed, row in results.items():
        print(seed, row, "hindsight", bounds[seed])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
