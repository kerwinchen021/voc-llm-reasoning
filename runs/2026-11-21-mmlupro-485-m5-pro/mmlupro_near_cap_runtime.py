"""Pair live fixed-448 inference against Original70 on exposed full batches."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_cap512_raw_readout import measure as decide
from mmlupro_fresh_confirmation import commit_pair
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import REG, late_choice
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-near-cap-runtime-development"
CAP = 448
GROUPS = 2


def collect(backend, q, v60, cfg, scorer, bank, pairs):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    meter = RequestLedger(backend)
    start = perf_counter()
    states = v60.checkpoint(meter, pairs, 64)
    drafts = v60.decode(meter, pairs, states, 0., CAP, cfg["phase"])
    evidence = [dict(id=p.id, seed=seed, state=state.to_dict(), answer=draft)
                for (p, seed), state, draft in zip(pairs, states, drafts, strict=True)]
    direct, _ = decide(meter, v60, scorer, bank, evidence)
    natural = [i for i, result in enumerate(direct) if result is None]
    extra_in = sum(r["submitted"] for r in direct if r is not None)
    extra_out = sum(r["generated"] for r in direct if r is not None)
    actions = {}
    if natural:
        group = [pairs[i] for i in natural]
        group_states = [states[i] for i in natural]
        finalized = v60.candidate(meter, q, group, group_states, [drafts[i] for i in natural], cfg["locked_v60_arm"])
        add_in, add_out = late_choice(meter, v60.short, group, group_states, finalized, scorer)
        extra_in += add_in
        extra_out += add_out
        actions = dict(zip(natural, finalized, strict=True))
    rows = []
    for i, ((problem, seed), r) in enumerate(zip(pairs, direct, strict=True)):
        answer = actions[i]["accepted"] if r is None else r"\boxed{" + r["value"] + "}"
        rows.append(dict(id=problem.id, seed=seed, answer=answer, correct=int(v60.short.score(problem, answer)),
                         action="natural" if r is None else "raw_448",
                         raw_readout=None if r is None else dict(r, adopted=True)))
    return dict(rows=rows, evidence=evidence, generated=meter.generated + extra_out,
                submitted=meter.submitted + extra_in, seconds=perf_counter() - start)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    near_path = root / NEAR / "AUDIT.json"
    near = read(near_path)
    regs = {"477": REG, "485": portable_voc.CROSS}
    seal = {study: portable_voc.hash_file(path) for study, path in regs.items()}
    plans = {study: portable_voc.verify_inputs(path, seal[study]) for study, path in regs.items()}
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path) == near["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    scorer_path = portable_voc.source_path(plans["477"]["scorer_path"])
    assert portable_voc.hash_file(scorer_path) == near["registration"]["scorer"]
    selected, questions = {}, {}
    for study in regs:
        source, questions[study], seeds, batches = controls(root, study)
        assert source == near["registration"]["sources"][study]
        available = [batch for batch in batches if len(batch[1]) == 8]
        group_id = lambda name: name.split("-", 1)[0]
        groups = sorted({group_id(b[0]) for b in available},
                        key=lambda g: sha256(f"{NAME}|{study}|{g}".encode()).hexdigest())[:GROUPS]
        for i, group in enumerate(groups):
            pair = sorted((b for b in available if group_id(b[0]) == group), key=lambda b: b[2])
            assert len(pair) == len(seeds) == 2 and pair[0][1] == pair[1][1]
            for j, entry in enumerate(pair):
                order = ["original70", "candidate"]
                if (i + j) % 2:
                    order.reverse()
                selected[study, entry[0]] = entry, order
    binding = dict(cap=CAP, registrations=seal, source=portable_voc.hash_file(near_path),
                   model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA,
                   batches={f"{s}/{n}": order for (s, n), (_, order) in selected.items()},
                   runner=portable_voc.hash_file(Path(__file__)))
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(binding=binding, started=utc(), batches={})
        assert prior["binding"] == binding
        hashes = dict(prior["batches"])
        if prior.get("status") == "complete":
            assert read(folder / "AUDIT.json")["binding"] == binding
            assert all(portable_voc.hash_file(folder / f) == h for f, h in hashes.items())
            return
        state = dict(binding=binding, started=prior["started"], states=0, target=8 * len(selected),
                     status="running", batches=hashes, errors=0)
        atomic(manifest, state)
        try:
            totals = defaultdict(lambda: defaultdict(Counter))
            scorer = load_score_module(scorer_path)
            for study, reg in regs.items():
                (folder / study).mkdir(exist_ok=True)
                backend, q, bank = v60.gate.backend_for(reg, plans[study])
                assert q.sha256 == portable_voc.Q_SHA and bank.keys() == questions[study].keys()
                warm = backend.prepare("What is two plus three?")
                backend.generate_many([(warm, 24, 103329 + i, True) for i in range(8)])
                for (cohort, name), ((_, ids, seed, _, draft, _), order) in selected.items():
                    if cohort != study:
                        continue
                    key = f"{study}/{name}"
                    original = checked_batch(root / NEAR / key, near["batches"][key])
                    assert (ids, seed) == (original["ids"], original["seed"])
                    pairs = [(bank[qid], seed) for qid in ids]
                    expected = dict(ids=ids, seed=seed, order=order, registration=binding)

                    def measure(arm):
                        if arm == "original70":
                            return baseline(backend, q, v60, pairs)
                        return collect(backend, q, v60, plans["477"], scorer, bank, pairs)

                    path = folder / key
                    hashes[key] = commit_pair(path, expected, hashes.get(key), measure, bank, parent.regrade, atomic)
                    for arm, receipt in read(path)["arms"].items():
                        hits, cost, _, _ = check_arm(receipt, ids, seed, arm, bank, parent.regrade)
                        totals[seed][arm].update(correct=sum(hits), n=len(hits), **cost)
                        if arm != "candidate":
                            continue
                        old = original["arms"][str(CAP)]["rows"]
                        archived = prefix_rows(draft["rows"], CAP, tokenizer)
                        reconstructed = Counter()
                        for i, (fresh, early, row, old_r, full_cost) in enumerate(zip(receipt["evidence"], archived,
                                receipt["rows"], old, reconcile(draft, tokenizer), strict=True)):
                            readout = row["raw_readout"]
                            if readout is not None:
                                problem = questions[study][ids[i]]
                                check_receipt(readout, request_budget(fresh, problem, tokenizer), problem)
                            expected_draft = (early["answer"] or {}).get("token_ids")
                            new_draft = (fresh["answer"] or {}).get("token_ids")
                            reconstructed["draft_changes"] += int(expected_draft != new_draft)
                            recorded = full_cost if old_r is None else (old_r["correct"],
                                old_r["base_out"] + old_r["generated"], old_r["base_in"] + old_r["submitted"])
                            reconstructed.update(correct=recorded[0], generated=recorded[1], submitted=recorded[2],
                                                 grading_changes=int(row["correct"] != recorded[0]))
                        totals[seed]["archived_candidate"].update(reconstructed)
                    state.update(states=state["states"] + len(ids), updated=utc())
                    atomic(manifest, state)
                    print(study, name, state["states"], state["target"], flush=True)
                del backend
            assert state["states"] == state["target"] and hashes.keys() == binding["batches"].keys()
            atomic(folder / "AUDIT.json", dict(binding=binding, batches=hashes, by_seed=totals,
                scope="Actual paired 448-token development smoke test on two full batches per seed. "
                      "Pair order is balanced, model loading and warm-up excluded. The historical replay "
                      "is checked against fresh generation without requiring numerical agreement. "
                      "Not an independent efficacy or full-cohort timing estimate."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
