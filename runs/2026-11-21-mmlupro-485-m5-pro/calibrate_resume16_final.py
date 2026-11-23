"""Question-grouped source-only test of choosing the final answer from already paid readouts."""
from collections import Counter
from pathlib import Path
import hashlib
import sys

import numpy as np
from sklearn.linear_model import Ridge

from collect_sciq_word_reviews import roster
from combine_native_rotation_evidence import centered, evidence
from fit_range_actions import sources
from measure_native_resume import training_inputs
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_native_entry_dispute_smoke import decide
from run_resume16_transfer import panels
from stage_range_training import ROOT, lines
from voc_baseline.grading import grade_answer


def observations(root):
    folder = root / ROOT
    src = folder / "sciq"
    word = src / "word-numbers"
    extra = folder / "range-training-mixed"
    inputs = [src/"train.jsonl", word/"training.jsonl", extra/"training.jsonl",
              word/"action-matrix/MATRIX.json", extra/"actions/MATRIX.json",
              word/"resume16/AUDIT.json", root/"short-option-rotation-development/live-smoke/MODEL.json"]
    gold = {q["id"]: q for q in lines(inputs[0]) + roster(word, "training") + lines(inputs[2])}
    matrix = {r["id"]: r for r in sources(root)}
    frozen = read(inputs[-1])
    bias = np.array(frozen["position_bias"])
    batches = []
    caps = read(inputs[-2])["receipts"]
    for name, _, entries in training_inputs(src, word):
        cap = checked_batch(word/"resume16"/name, caps[name])
        batches.append((entries, cap["rows"]))
    for name, digest in read(inputs[4])["receipts"].items():
        b = checked_batch(extra/"actions"/name, digest)
        batches.append((b["early"], b["capped"]))
    rows = []
    for entries, capped in batches:
        for e in entries:
            n = e["native"]
            k, seed = n["id"], n["seed"]
            q = gold[k]
            cap = capped.get(k)
            assert bool(cap) == bool(n["forced"])
            ro = cap["readout"] if cap else n["readout"]
            length = n["length"] - 1 + cap["kept"] if cap else n["length"]
            choice, _ = decide(frozen, dict(readout=ro, length=length), e["entry"])
            assert choice == (cap["choice"] if cap else e["i"])
            labels = [grade_answer(r"\boxed{"+v+"}", q["answer"], q["grader"]).correct for v in options(q["question"])]
            assert sum(labels) == 1
            hit, gen, total = matrix[k]["outcomes"][(103303, 103307).index(seed)][1]
            assert int(labels[choice]) == hit
            native = centered(ro["scores"])
            prior = evidence(e["entry"], bias)
            vote = np.mean([np.eye(4)[d["choice"]] for d in e["entry"]], axis=0)
            # All features are available at deployment and shared across option positions.
            main = np.column_stack((np.eye(4)[choice], native, prior, vote, native * prior))
            x = np.column_stack((main, main * bool(cap)))
            rows.append(dict(id=k, seed=seed, group=matrix[k]["form"], gold=labels.index(True),
                             choice=choice, x=x, gen=gen, total=total))
    assert len(rows) == len({(r["id"], r["seed"]) for r in rows}) == 340
    return rows, {str(p.relative_to(root)): hash_file(p) for p in inputs}


def heldout(rows, key):
    result = []
    for fold in sorted({key(r) for r in rows}):
        train = [r for r in rows if key(r) != fold]
        test = [r for r in rows if key(r) == fold]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        model = Ridge(alpha=20)
        model.fit(np.vstack([r["x"] for r in train]), np.eye(4)[[r["gold"] for r in train]].ravel())
        for r in test:
            pred = int(np.argmax(model.predict(r["x"])))
            result.append(dict(id=r["id"], seed=r["seed"], group=r["group"], old=r["choice"],
                               new=pred, gold=r["gold"], gen=r["gen"], total=r["total"]))
    return result



def development_ceiling(root):
    """Retrospective bound for keeping fixed16 or taking either observed readout's top choice."""
    word = root / ROOT / "sciq/word-numbers"
    live = word / "resume16-live"
    hashes = read(live/"AUDIT.json")["receipts"]
    bias = np.array(read(root/"short-option-rotation-development/live-smoke/MODEL.json")["position_bias"])
    totals = {}
    short = root/"short-option-rotation-development/mmlu-transfer/arc-all-short"
    short_hashes = read(short/"AUDIT.json")["receipts"]
    for name, (panel, questions, baseline, _, _) in panels(root, word).items():
        records = checked_batch(live/name, hashes[name])["rows"]
        other = checked_batch(short/name, short_hashes[name])["rows"] if name in short_hashes else None
        for e, q, base in zip(records, questions, baseline, strict=True):
            assert e["id"] == q["id"] == base["problem_id"]
            choices = options(q["question"])
            labels = [grade_answer(r"\boxed{"+v+"}", q["answer"], q["grader"]).correct for v in choices]
            assert sum(labels) == 1
            menu = [e["choice"], e["readout"]["choice"], int(evidence(e["entry"], bias).argmax())]
            base_answer = (base["raw"].get("answer") or {}).get("text","")
            baseline_hit = grade_answer(base_answer, q["answer"], q["grader"]).correct
            c = totals.setdefault(panel, {}).setdefault(str(e["seed"]), Counter())
            if other is not None:
                independent_answer = other[q["id"]]["answer"]
                extra_hit = grade_answer(independent_answer, q["answer"], q["grader"]).correct
                c.update(only_separate_short=int(extra_hit and not any(labels[i] for i in menu)))
            c.update(n=1, fixed=int(labels[menu[0]]), attainable=int(any(labels[i] for i in menu)),
                     baseline=int(baseline_hit), gen=e["gen"], baseline_gen=base["output_tokens"],
                     total=e["total"], baseline_total=base["output_tokens"]+base["input_tokens_submitted"])
    return totals


def run(root):
    rows, receipts = observations(root)
    reports = {}
    for name, key in [("question_fivefold", lambda r: int(hashlib.sha256(r["id"].encode()).hexdigest(),16) % 5),
                      ("held_source", lambda r: r["group"])]:
        results = heldout(rows, key)
        by_seed = {}
        for r in results:
            c = by_seed.setdefault(str(r["seed"]), Counter())
            c.update(n=1, old=int(r["old"]==r["gold"]), new=int(r["new"]==r["gold"]),
                     changed=int(r["old"]!=r["new"]),gen=r["gen"],total=r["total"])
        reports[name] = dict(by_seed=by_seed, rows=results)
    eligible = all(v["new"] > v["old"] for p in reports.values() for v in p["by_seed"].values())
    output = root/ROOT/"range-training-mixed"/"RESUME16_FINAL_SOURCE.json"
    atomic(output, dict(independent=False, training_only=True, method=hash_file(Path(__file__)),
                        receipts=receipts, reports=reports, eligible_for_development=eligible,
                        rule="Fixed ridge penalty 20, option-shared scores. Require both seeds to gain in both held-question and held-source tests before development. Reuses unchanged token observations and deterministic answer mapping. Cost from archived action 1, no new wall time."))
    ceiling = development_ceiling(root)
    development = root/ROOT/"sciq/word-numbers/resume16-live"
    atomic(output.with_name("RESUME16_FINAL_CEILING.json"),
           dict(independent=False, oracle=True, source=hash_file(development/"AUDIT.json"),
                by_panel=ceiling, scope="Historical fixed16 full-policy receipts. Label-informed upper bound over fixed choice, numeric top and position-adjusted question-only top. Unchanged fixed16 bill. Separate short-answer fixes are counted only on misses by all three available choices, before paying for that extra action. No candidate selection on these labels."))
    print(ceiling)
    print({k:v["by_seed"] for k,v in reports.items()}, "eligible", eligible)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
