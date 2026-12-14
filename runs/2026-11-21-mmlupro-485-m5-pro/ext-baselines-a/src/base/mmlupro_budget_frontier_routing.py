"""Evaluate a held-batch cap selector on the completed fixed-budget sweep."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack, vstack
from tokenizers import Tokenizer

from mathbench_transfer_fit import features
from mmlupro_budget_frontier_live import CAPS, NAME
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_v60_submitted_audit import read, recover
import portable_voc
from voc_baseline.grading import numeric_value


FIXED = (384, *CAPS)
LABELS = tuple(f"Fixed v60/{cap}" for cap in FIXED) + ("Original70",)


def native_state(row):
    state = row["state"]
    return state["prompt"], state["reasoning"], state["text"], state["finish_reason"]


def checkpoint_draft(short, others):
    draft = short["answer"]
    if draft is None:
        assert all(row["answer"] is None for row in others)
        return {"answer":None}
    ids = draft["token_ids"]
    assert len(ids) <= min(FIXED)
    for row in others:
        extended = row["answer"]["token_ids"]
        assert extended[:len(ids)] == ids
        if draft["finish_reason"] != "length":
            assert extended == ids
    # Use the draft before cap-specific repair, restart, fallback or choice readout.
    return {"answer":draft}


def reconcile(arm, tokenizer):
    rows = arm["rows"]
    inputs = [recover(row, tokenizer) for row in rows]
    assert sum(inputs) == arm["submitted"]
    assert sum(row["output_tokens"] for row in rows) == arm["generated"]
    return [(int(row["correct"]), row["output_tokens"], count)
            for row, count in zip(rows, inputs, strict=True)]


def paired_budget_limits(ledger, seeds, questions):
    """Bound the feasible gains for a global lottery and a label-aware shared cap."""
    ids = sorted(set(questions))
    n, arms = len(ids), len(FIXED)
    index = {(qid, int(seed)):i for i, (qid, seed) in enumerate(zip(questions, seeds, strict=True))}
    data = np.array([[ledger[index[q, s]] for q in ids] for s in SEEDS])
    control = data[:, :, -1].sum(axis=1)
    correct, generated, submitted = data[:, :, :-1].transpose(3, 0, 1, 2)
    limit = control[:, 1] // 2
    hit_floor = control[:, 0] + (n + 999) // 1000
    total_g, total_hit = generated.sum(axis=1), correct.sum(axis=1)
    costs = np.column_stack((total_g, np.zeros(len(SEEDS))))
    gains = np.column_stack((-total_hit, np.ones(len(SEEDS))))
    feasible = linprog(np.r_[np.zeros(arms), -1.], A_ub=np.vstack((costs, gains)),
        b_ub=np.r_[limit, -control[:, 0]], A_eq=np.r_[np.ones(arms), 0.][None, :],
        b_eq=[1.], bounds=[(0., 1.)]*arms+[(None, None)], method="highs")
    assert feasible.status in (0, 2), feasible.message
    mixture = dict(feasible_under_generation_budget=bool(feasible.success))
    if feasible.success:
        weights = feasible.x[:-1]
        assert np.allclose(weights.sum(), 1.) and (total_g @ weights <= limit + 1e-6).all()
        mixture.update(weights=dict(zip(LABELS[:-1], weights.tolist(), strict=True)),
            expected_correct=dict(zip(SEEDS, (total_hit @ weights).tolist())),
            expected_generated_saving_pct=dict(zip(SEEDS, (100 * (1 - total_g @ weights / control[:, 1])).tolist())),
            worst_expected_gain_pp=float(100 * feasible.x[-1] / n),
            satisfies_accuracy_in_expectation=bool(np.all(total_hit @ weights >= control[:, 0]+.001*n-1e-7)))

    choices = csr_matrix((np.ones(n * arms), (np.repeat(np.arange(n), arms), np.arange(n * arms))),
                         shape=(n, n * arms + 1))
    base_cost = generated.reshape(len(SEEDS), n * arms)
    base_hit = correct.reshape(len(SEEDS), n * arms)
    zero = csr_matrix((len(SEEDS), 1))
    budget_rows = hstack((csr_matrix(base_cost), zero))
    gain_rows = hstack((csr_matrix(base_hit), csr_matrix(-np.ones((len(SEEDS), 1)))))
    max_gain = LinearConstraint(vstack((choices, budget_rows, gain_rows), format="csc"),
        np.r_[np.ones(n), np.full(len(SEEDS), -np.inf), control[:, 0]],
        np.r_[np.ones(n), limit, np.full(len(SEEDS), np.inf)])
    result = milp(np.r_[np.zeros(n*arms), -1.], integrality=np.ones(n*arms+1),
        bounds=Bounds(np.r_[np.zeros(n*arms), -n], np.r_[np.ones(n*arms), n]), constraints=max_gain,
        options={"time_limit":30.})
    assert result.status in (0, 1, 2), result.message
    shared = dict(solver_status=int(result.status), optimum_proven=bool(result.success),
                  feasible_under_generation_budget=True if result.x is not None else False if result.status == 2 else None)
    if result.x is not None:
        selected = np.rint(result.x[:-1]).astype(int).reshape(n, arms)
        assert np.all(selected.sum(axis=1) == 1)
        index = selected.argmax(axis=1)
        hits, gen, inp = data[:, np.arange(n), index].sum(axis=1).T
        worst = (hits - control[:, 0]).min()
        assert np.all(gen <= limit) and worst >= round(result.x[-1])
        assert worst == round(result.x[-1]) or not result.success
        shared.update(cap_counts=dict(zip(LABELS[:-1], selected.sum(axis=0).tolist(), strict=True)),
            correct=dict(zip(SEEDS, hits.tolist())),
            generated_saving_pct=dict(zip(SEEDS, (100 * (1 - gen / control[:, 1])).tolist())),
            total_saving_pct=dict(zip(SEEDS, (100 * (1 - (gen + inp) / control[:, 1:].sum(axis=1))).tolist())),
            achieved_worst_gain_pp=float(100 * worst / n),
            satisfies_accuracy_for_both=bool(np.all(hits >= hit_floor)))
    return dict(global_mixture_in_expectation=mixture, hindsight_shared_cap_per_question=shared,
                required_correct=dict(zip(SEEDS, hit_floor.tolist())))


def run(root, wait):
    folder = root / NAME
    if wait:
        with (folder / "worker.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
    clock = perf_counter()
    manifest = read(folder / "manifest.json")
    assert (manifest["status"], manifest["states"], manifest["model_calls"], manifest["errors"]) == (
        "complete", 954, 2862, 0)
    audit_path = folder / "AUDIT.json"
    audit = read(audit_path)
    registration = audit["registration"]
    assert registration == manifest["registration"] and audit["states"] == 954 and len(audit["batches"]) == 120
    assert registration["runner"] == portable_voc.hash_file(Path(__file__).with_name("mmlupro_budget_frontier_live.py"))
    assert (registration["model"], registration["q"]) == (portable_voc.MODEL_SHA, portable_voc.Q_SHA)
    reference = root / "mmlupro-477-route-confirmation"
    fixed384 = root / "mmlupro-477-full-batch-development"
    assert [portable_voc.hash_file(x / "AUDIT.json") for x in (reference, fixed384)] == [
        registration["reference"], registration["source"]]
    ref_audit = read(reference / "AUDIT.json")
    short_audit = read(fixed384 / "AUDIT.json")
    tokenizer_path = portable_voc.ROOT / portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    cohort = {x["id"]: x for x in map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines())}
    groups, seeds, questions, design, with_prefix, with_draft, ledger, presence = [], [], [], [], [], [], [], {}
    for name, checksum in sorted(audit["batches"].items()):
        paths = [x / "batches" / name for x in (folder, fixed384, reference)]
        assert list(map(portable_voc.hash_file, paths)) == [
            checksum, short_audit["batch_hashes"][name], ref_audit["verified_batches"][name]]
        sweep, control, old = map(read, paths)
        ids, seed = sweep["ids"], sweep["seed"]
        assert (ids, seed) == (control["ids"], control["seed"]) == (old["ids"], old["seed"])
        group = sha256(("draft-action-v1|" + name.split("-", 1)[0]).encode()).digest()[0] % 5
        arms = [control, *[sweep["arms"][str(cap)] for cap in CAPS]]
        cost = [reconcile(arm, tokenizer) for arm in arms]
        records = [arm["rows"] for arm in arms]
        for i, (qid, left, batch_row) in enumerate(zip(ids, old["arms"]["original70"]["rows"],
                                                       zip(*records, strict=True), strict=True)):
            assert (left["problem_id"], left["seed"]) == (qid, seed)
            assert (qid, seed) not in presence and presence.get((qid, next(s for s in SEEDS if s != seed)), group) == group
            presence[qid, seed] = group
            assert {(row["id"], row["seed"]) for row in batch_row} == {(qid, seed)}
            prompt, reasoning, text, finish = native_state(batch_row[0])
            assert all(native_state(row) == (prompt, reasoning, text, finish) for row in batch_row[1:])
            assert len(reasoning) <= 64
            common = dict(answer=dict(text=text, token_ids=reasoning, finish_reason=finish))
            question = cohort[qid]
            values = [float(numeric_value(option)) for option in options(question["question"])]
            static = features(question)
            prefix_design = np.r_[static, draft_features(common, values)]
            shortest = FIXED.index(min(FIXED))
            checkpoint = checkpoint_draft(batch_row[shortest], batch_row[:shortest] + batch_row[shortest+1:])
            design.append(static)
            with_prefix.append(prefix_design)
            with_draft.append(np.r_[prefix_design, draft_features(checkpoint, values)])
            ledger.append([*[arm[i] for arm in cost],
                           (left["correct"], left["output_tokens"], left["input_tokens_submitted"])])
            groups.append(group)
            seeds.append(seed)
            questions.append(qid)
    assert len(presence) == 954 and len(cohort) == 477 and set(groups) == set(range(5))
    ledger = np.asarray(ledger)
    groups, seeds = np.asarray(groups), np.asarray(seeds)
    for seed in SEEDS:
        rows = ledger[seeds == seed]
        assert len(rows) == 477
        for i, label in enumerate(LABELS):
            hit, generated, submitted = rows[:, i].sum(axis=0)
            control = audit["by_seed"][str(seed)][label]
            assert (hit, generated / 477, (generated + submitted) / 477) == (
                control["correct"], control["generated_per_question"], control["total_per_question"])
    ref = ledger[:, -1].copy()
    ref[:, 2] += ref[:, 1]
    test_inputs = {"question":np.asarray(design), "question_and_native_prefix":np.asarray(with_prefix),
                   "after_224_answer_tokens":np.asarray(with_draft)}
    result = stage_replay(LABELS[:-1], test_inputs, *ledger[:, :-1].transpose(2, 0, 1),
                          np.ones(ledger[:, :-1].shape[:2], dtype=bool), ref, groups, seeds)
    limits = paired_budget_limits(ledger, seeds, questions)
    destination = folder / "HELD_BATCH_CAP_ROUTING.json"
    tmp = destination.with_suffix(".next")
    tmp.write_text(json.dumps(dict(states=len(presence), batches=len(audit["batches"]),
        witness_cap_sweep_sha256=portable_voc.hash_file(audit_path),
        runner_sha256=portable_voc.hash_file(Path(__file__)), analysis_seconds=perf_counter() - clock,
        results=result, paired_budget_limits=limits,
        scope="Four fully measured v60 arms. Assigned cap uses either question-only information or the "
        "already paid native 64-token prefix. A third stage also sees the shared answer draft up to 224 tokens. "
        "Each prefix was verified identical across applicable arms. The third stage never observes any post-cap "
        "repair, option readout, or final accepted answer. Replay assumes continuation without a second prefill. "
        "Original70 is the cost/accuracy reference. The same question stays in the same fold across both seeds. "
        "Per-state input submissions reconcile to the measured batch totals for all four caps. "
        "The global mixture is a fixed expectation across both seeds, not a run. The shared-cap hindsight bound "
        "uses recorded outcomes to choose one common cap per question and is not a deployable policy. "
        "Adaptive strategy and timing are not measured online here; the independent holdout was not accessed."),
        indent=2) + "\n")
    tmp.replace(destination)
    print(json.dumps(result["nested"], indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--wait" in sys.argv[2:])
