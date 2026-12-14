"""Measure continuation and late readout on capped v60/512 development drafts."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import proposal
from mmlupro_budget_frontier_live import NAME as SOURCE
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_draft_actions import make_requests
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import recover
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-cap512-continuation-development"
CAPS = (112, 224)
MODES = ("box", "readout", "guarded_readout")
READOUT_MARGIN = .4
LABELS = ("fixed_512", *(f"{mode}_{cap}" for cap in CAPS for mode in MODES))


def measure(backend, short, scorer, pairs, originals, limit):
    requests, slots = make_requests(backend, short, pairs, originals, "resume")
    requests = [(context, limit, seed, sample) for context, _, seed, sample in requests]
    pending, result = [], [None] * len(originals)
    start = perf_counter()
    draws = backend.generate_to_box(requests)
    decode_seconds = perf_counter() - start
    for (i, problem, offered), request, draw in zip(slots, requests, draws, strict=True):
        prior_ids = originals[i]["answer"]["token_ids"]
        joined = backend.tokenizer.decode(prior_ids + draw.token_ids, skip_special_tokens=True)
        matched = proposal(short.complete_box(joined) or "", offered)
        attempt = dict(submitted=len(request[0]), generated=len(draw.token_ids), complete=matched is not None,
                       choice=matched, finish=draw.finish_reason)
        result[i] = attempt
        if matched is not None:
            attempt["correct"] = int(short.score(problem, r"\boxed{" + matched + "}"))
            continue
        cue = backend.encode("\n\nSelect the numerical choice justified by the calculation. Final answer: " + r"\boxed{")
        tail = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
        context = request[0] + tail + cue
        encoded = [backend.encode(value + "}") for value in offered]
        pending.append((attempt, problem, (context, encoded, offered, 0)))
    start = perf_counter()
    scored = scorer(backend, [case for _, _, case in pending]) if pending else []
    for (attempt, problem, case), (choice, margin, tokens) in zip(pending, scored, strict=True):
        context, encoded, _, _ = case
        attempt["readout"] = dict(choice=choice, margin=margin, generated=tokens,
            submitted=len(context) + len(encoded) * (max(map(len, encoded)) - 1),
            correct=int(short.score(problem, r"\boxed{" + choice + "}")))
    return result, {"decode":decode_seconds, "readout":perf_counter() - start}


def account(base, attempt, submitted):
    fallback = incumbent(base, None, submitted)
    if attempt is None:
        return [fallback] * len(MODES)
    direct = incumbent(base, attempt, submitted)
    if attempt["complete"]:
        return [direct] * len(MODES)
    choice = attempt["readout"]
    prior = base["ledger"]["prefix"] + base["ledger"]["answer"]
    initial_input = len(base["state"]["prompt"]) + attempt["submitted"] - base["ledger"]["answer"]
    adopts = (choice["correct"], prior + attempt["generated"] + choice["generated"],
              initial_input + attempt["submitted"] + choice["submitted"])
    rejects = (direct[0], direct[1] + choice["generated"], direct[2] + choice["submitted"])
    return [direct, adopts, adopts if choice["margin"] >= READOUT_MARGIN else rejects]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    src, ref, target = (root / name for name in (SOURCE, "mmlupro-477-route-confirmation", NAME))
    source_audit = src / "AUDIT.json"
    reference_audit = ref / "AUDIT.json"
    audit, original, upstream = read(source_audit), read(reference_audit), read(src / "manifest.json")
    assert (upstream["status"], upstream["states"], upstream["model_calls"], upstream["errors"]) == (
        "complete", 954, 2862, 0)
    assert audit["registration"] == upstream["registration"]
    assert portable_voc.hash_file(reference_audit) == audit["registration"]["reference"]
    (target / "batches").mkdir(parents=True, exist_ok=True)
    with (target / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = portable_voc.hash_file(REG)
        assert seal == audit["registration"]["registration"]
        plan = portable_voc.verify_inputs(REG, seal)
        manifest = target / "manifest.json"
        protocol = dict(registration=seal, source=portable_voc.hash_file(source_audit),
            runner=portable_voc.hash_file(Path(__file__)), model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA,
            caps=list(CAPS), reference=portable_voc.hash_file(reference_audit), readout_margin=READOUT_MARGIN)
        state = dict(registration=protocol, status="running", states=0, target=954, decode_calls=0, errors=0,
                     started=read(manifest)["started"] if manifest.exists() else utc())
        if manifest.exists():
            assert read(manifest)["registration"] == protocol
        atomic(manifest, state)
        try:
            backend, q, bank = v60.gate.backend_for(REG, plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            scorer = load_score_module(Path(plan["scorer_path"]))
            tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
            cohort = {r["id"]:r for r in map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines())}
            covered, results, design, groups, seeds, reference, eligible = {}, [], [], [], [], [], []
            batch_hashes = {}
            timing = defaultdict(Counter)
            capped = Counter()
            for name, digest in sorted(audit["batches"].items()):
                path = src / "batches" / name
                comparison = ref / "batches" / name
                assert portable_voc.hash_file(path) == digest
                assert portable_voc.hash_file(comparison) == original["verified_batches"][name]
                series, old = read(path), read(comparison)
                ids, seed = series["ids"], series["seed"]
                assert (ids, seed) == (old["ids"], old["seed"])
                base = series["arms"]["512"]
                rows = base["rows"]
                inputs = [recover(row, tokenizer) for row in rows]
                assert sum(inputs) == base["submitted"]
                pairs = [(bank[qid], seed) for qid in ids]
                file = target / "batches" / name
                if not file.exists():
                    trials, wall = {}, {}
                    for cap in CAPS:
                        trials[str(cap)], wall[str(cap)] = measure(backend, v60.short, scorer, pairs, rows, cap)
                    atomic(file, dict(ids=ids, seed=seed, source=digest, trials=trials, wall=wall))
                saved = read(file)
                assert (saved["ids"], saved["seed"], saved["source"]) == (ids, seed, digest)
                group = sha256(("draft-action-v1|" + name.split("-", 1)[0]).encode()).digest()[0] % 5
                for cap in CAPS:
                    timing[seed].update({f"{phase}_{cap}":value for phase,value in saved["wall"][str(cap)].items()})
                for i, (qid, row, ctrl) in enumerate(zip(ids, rows, old["arms"]["original70"]["rows"], strict=True)):
                    assert (row["id"], row["seed"]) == (qid, seed) == (ctrl["problem_id"], ctrl["seed"])
                    assert (qid, seed) not in covered and covered.get((qid, next(s for s in SEEDS if s != seed)), group) == group
                    covered[qid, seed] = group
                    can = (row["answer"] or {}).get("finish_reason") == "length"
                    by_cap = [saved["trials"][str(cap)][i] for cap in CAPS]
                    assert all((trial is not None) == can for trial in by_cap)
                    if can:
                        capped[seed] += 1
                        for cap, trial in zip(CAPS, by_cap, strict=True):
                            assert 0 < trial["generated"] <= cap and trial["submitted"] > 0
                            selected = trial if trial["complete"] else trial["readout"]
                            assert selected["correct"] == v60.short.score(bank[qid], r"\boxed{" + selected["choice"] + "}")
                    sample = cohort[qid]
                    choices = [float(numeric_value(val)) for val in options(sample["question"])]
                    design.append(np.r_[features(sample), draft_features(row, choices)])
                    results.append([incumbent(row, None, inputs[i]),
                                    *(outcome for attempt in by_cap for outcome in account(row, attempt, inputs[i]))])
                    groups.append(group)
                    seeds.append(seed)
                    reference.append((ctrl["correct"], ctrl["output_tokens"],
                                      ctrl["output_tokens"] + ctrl["input_tokens_submitted"]))
                    eligible.append(can)
                batch_hashes[name] = portable_voc.hash_file(file)
                state.update(states=len(covered), decode_calls=len(CAPS) * sum(capped.values()), updated=utc())
                atomic(manifest, state)
                print(json.dumps({k:state[k] for k in ("states", "decode_calls", "errors")}), flush=True)
            assert capped == {103303:69, 103307:82} and len(covered) == 954 and set(groups) == set(range(5))
            availability = np.repeat(np.asarray(eligible)[:, None], len(LABELS), axis=1)
            availability[:, 0] = True
            ledger, seeds = np.asarray(results), np.asarray(seeds)
            for seed in SEEDS:
                hit, gen, inp = ledger[seeds == seed, 0].sum(axis=0)
                known = audit["by_seed"][str(seed)]["Fixed v60/512"]
                assert (hit, gen / 477, (gen + inp) / 477) == (
                    known["correct"], known["generated_per_question"], known["total_per_question"])
            result = stage_replay(LABELS, {"raw_capped_draft":np.asarray(design)}, *ledger.transpose(2, 0, 1),
                                  availability, np.asarray(reference), np.asarray(groups), seeds)
            atomic(target / "AUDIT.json", dict(registration=protocol, states=len(covered), cap_counts=capped,
                batches=batch_hashes, measured_seconds=timing, result=result,
                scope="Exposed 477-question development panel only. "
                "Resume the pinned v60 cap-512 draft at 112 or 224 additional output tokens. Score a separately "
                "charged option readout when no exact box appears. Fall back to the measured original recovery "
                "on rejection and charge every attempted branch. The trigger sees only the question and the raw "
                "draft, before any recovery. Adaptive timing requires a fresh end-to-end run."))
            state["status"] = "complete"
        except BaseException as err:
            state.update(status="interrupted", errors=1, error=f"{type(err).__name__}: {err}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
