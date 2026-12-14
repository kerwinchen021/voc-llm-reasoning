"""Test a brief, directed final calculation from the 432-token draft."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_bounded_correction import proposal
from mmlupro_cap384_raw_readout import check_receipt, request_budget, tally
from mmlupro_cap512_live_gate import choose_values
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.inference import derived_seed
from voc_controller.state import State


NAME = "mmlupro-near-cap-compact-finish-development"
CAP = 432
EXTRA = 24
GROUPS = 12
CUE = ("\n\nComplete the shortest calculation needed to choose the answer. "
       "Use one equation at most, then put just the listed numerical value in " + r"\boxed{}" + ".\n")
READOUT = "\n\nUse the calculation to pick a listed value. Final answer: " + r"\boxed{"


def measure(backend, short, scorer, bank, rows):
    sampling = replace(backend.sampling, temperature=0.)
    pending, requests = [], []
    for i, row in enumerate(rows):
        draft = row["answer"]
        if not draft or draft["finish_reason"] != "length":
            continue
        problem = bank[row["id"]]
        context = short.complete_state_input(backend, State.from_dict(row["state"])) + draft["token_ids"]
        requests.append((context + backend.encode(CUE), EXTRA,
                         derived_seed(row["seed"], row["id"], NAME), sampling))
        pending.append((i, problem, options(problem.question)))
    started = perf_counter()
    draws = backend.generate_to_box(requests) if requests else []
    records, fallback = [None] * len(rows), []
    for (i, problem, offered), request, draw in zip(pending, requests, draws, strict=True):
        value = proposal(short.complete_box(draw.text) or "", offered)
        record = dict(draw=asdict(draw), submitted=len(request[0]), choice=value)
        records[i] = record
        if value is None:
            tail = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
            fallback.append((record, request[0] + tail + backend.encode(READOUT), offered))
    scored = choose_values(backend, scorer, [(context, offered) for _, context, offered in fallback])
    for (record, _, _), result in zip(fallback, scored, strict=True):
        record["choice"] = result["value"]
        record["readout"] = result
    return records, perf_counter() - started


def trial_cost(row, problem, record, tokenizer, baseline_budget):
    initial_in, initial_out, _, widths = baseline_budget
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    tokens = record["draw"]["token_ids"]
    assert len(tokens) <= EXTRA
    assert initial_out == CAP + len(row["state"]["reasoning"])
    assert record["choice"] in widths
    first_submit = initial_in - len(row["state"]["prompt"]) + CAP + len(encode(CUE))
    assert record["submitted"] == first_submit
    follow = record.get("readout")
    length = len(tokens)
    if follow:
        tail = length - int(record["draw"]["finish_reason"] == "eos")
        second_submit = first_submit + tail + len(encode(READOUT)) + len(widths) * (max(widths.values()) - 1)
        assert (follow["value"], follow["generated"], follow["submitted"]) == (
            record["choice"], widths[record["choice"]], second_submit)
        return initial_out + length + follow["generated"], initial_in + first_submit + second_submit
    return initial_out + length, initial_in + first_submit


def run(root, followup=False):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic
    from voc_baseline.grading import grade_answer

    near_path = root / NEAR / "AUDIT.json"
    near = read(near_path)
    regs = {"477": REG}
    if not followup:
        regs["485"] = portable_voc.CROSS
    inputs = {study: controls(root, study) for study in regs}
    plans = {study: portable_voc.verify_inputs(path, portable_voc.hash_file(path)) for study, path in regs.items()}
    scorer_path = portable_voc.source_path(plans["477"]["scorer_path"])
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(token_path))
    pilot_folder = root / NAME
    pilot_path = pilot_folder / "AUDIT.json"
    completed = set()
    if followup:
        pilot = read(pilot_path)
        pilot_status = read(pilot_folder / "manifest.json")
        assert (pilot_status["status"], pilot_status["states"], pilot_status["errors"]) == ("complete", 384, 0)
        assert pilot_status["registration"] == pilot["registration"]
        assert pilot["registration"]["baseline"] == portable_voc.hash_file(near_path)
        assert pilot["registration"]["prompt"] == CUE and pilot["registration"]["fallback"] == READOUT
        assert (pilot["registration"]["checkpoint"], pilot["registration"]["extra"]) == (CAP, EXTRA)
        assert all(portable_voc.hash_file(pilot_folder / f) == h for f, h in pilot["batches"].items())
        completed = {Path(f).name for f in pilot["batches"] if f.startswith("477/")}
        assert len(completed) == 2 * GROUPS
    jobs = {}
    for study, (_, _, seeds, batches) in inputs.items():
        if followup:
            jobs[study] = [batch for batch in batches if batch[0] not in completed]
            assert len(jobs[study]) + len(completed) == 120
            continue
        full_batches = [batch for batch in batches if len(batch[1]) == 8]
        groups = sorted({b[0].split("-", 1)[0] for b in full_batches},
                        key=lambda group: sha256(f"{NAME}|{study}|{group}".encode()).hexdigest())[:GROUPS]
        jobs[study] = [b for b in full_batches if b[0].split("-", 1)[0] in groups]
        for group in groups:
            pair = [b for b in jobs[study] if b[0].split("-", 1)[0] == group]
            assert len(pair) == len(seeds) == 2 and pair[0][1] == pair[1][1]
            assert {b[2] for b in pair} == set(seeds)
        assert len(jobs[study]) == 2 * GROUPS
    protocol = dict(checkpoint=CAP, extra=EXTRA, prompt=CUE, fallback=READOUT,
                    scorer=portable_voc.hash_file(scorer_path), tokenizer=portable_voc.hash_file(token_path),
                    baseline=portable_voc.hash_file(near_path), model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA,
                    sources={study: data[0] for study, data in inputs.items()},
                    registrations={study: portable_voc.hash_file(path) for study, path in regs.items()},
                    files=[f"{study}/{b[0]}" for study, batches in jobs.items() for b in batches],
                    runner=portable_voc.hash_file(Path(__file__)))
    if followup:
        protocol["pilot"] = portable_voc.hash_file(pilot_path)
    folder = root / ("mmlupro-near-cap-compact-finish-477-followup-development" if followup else NAME)
    folder.mkdir(exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(manifest) if manifest.is_file() else dict(registration=protocol, started=utc())
        if not followup and prior.get("status") == "complete" and prior["registration"] != protocol:
            pilot_runner = root / "archived-run-sources" / "mmlupro_near_cap_compact_finish-pilot.py"
            protocol["runner"] = portable_voc.hash_file(pilot_runner)
        assert prior["registration"] == protocol
        if prior.get("status") == "complete":
            proof = read(folder / "AUDIT.json")
            assert proof["registration"] == protocol
            assert all(portable_voc.hash_file(folder / f) == h for f, h in proof["batches"].items())
            return
        state = dict(registration=protocol, status="running", started=prior["started"], states=0,
                     target=sum(len(b[1]) for batches in jobs.values() for b in batches), requests=0, errors=0)
        assert state["target"] == (762 if followup else 384)
        atomic(manifest, state)
        try:
            totals = defaultdict(lambda: defaultdict(Counter))
            scorer = load_score_module(scorer_path)
            hashes = {}
            for study, batches in jobs.items():
                _, questions, _, _ = inputs[study]
                backend, q, bank = v60.gate.backend_for(regs[study], plans[study])
                assert q.sha256 == portable_voc.Q_SHA and bank.keys() == questions.keys()
                (folder / study).mkdir(exist_ok=True)
                for name, ids, seed, _, base, reference in batches:
                    key = f"{study}/{name}"
                    prior_batch = checked_batch(root / NEAR / key, near["batches"][key])
                    assert (prior_batch["ids"], prior_batch["seed"]) == (ids, seed)
                    path = folder / key
                    rows = prefix_rows(base["rows"], CAP, tokenizer)
                    if not path.exists():
                        replies, seconds = measure(backend, v60.short, scorer, bank, rows)
                        atomic(path, dict(seed=seed, ids=ids, source=near["batches"][key], rows=replies, seconds=seconds))
                    saved = read(path)
                    assert (saved["ids"], saved["seed"], saved["source"]) == (ids, seed, near["batches"][key])
                    baseline = prior_batch["arms"][str(CAP)]
                    total = totals[seed]
                    total["compact"]["component_seconds"] += saved["seconds"]
                    total["direct_432"]["component_seconds"] += baseline["readout_seconds"]
                    for qid, row, current, direct, stock, old in zip(ids, rows, saved["rows"], baseline["rows"],
                            reconcile(base, tokenizer), reference["rows"], strict=True):
                        assert (qid, seed) == (row["id"], row["seed"]) == (old["problem_id"], old["seed"])
                        original = old["correct"], old["output_tokens"], old["input_tokens_submitted"]
                        compact_result = direct_result = stock
                        capped = (row["answer"] or {}).get("finish_reason") == "length"
                        assert (current is not None) == (direct is not None) == capped
                        if capped:
                            problem = questions[qid]
                            budget = request_budget(row, problem, tokenizer)
                            check_receipt(direct, budget, problem)
                            direct_result = (direct["correct"], direct["base_out"] + direct["generated"],
                                             direct["base_in"] + direct["submitted"])
                            generated, submitted = trial_cost(row, problem, current, tokenizer, budget)
                            answer = r"\boxed{" + current["choice"] + "}"
                            hit = int(grade_answer(answer, problem["answer"], problem["grader"]).correct)
                            compact_result = hit, generated, submitted
                            state["requests"] += 1
                            total["compact"].update(changed=int(current["choice"] != direct["value"]),
                                improved=int(hit > direct["correct"]), regressed=int(hit < direct["correct"]),
                                fallback=int("readout" in current))
                        for name_arm, result in (("original70", original), ("direct_432", direct_result),
                                                 ("compact", compact_result)):
                            tally(total, name_arm, result, original)
                    hashes[key] = portable_voc.hash_file(path)
                    state.update(states=state["states"] + len(ids), updated=utc())
                    atomic(manifest, state)
                    print({k: state[k] for k in ("states", "target", "requests", "errors")}, flush=True)
                del backend
            assert state["states"] == state["target"] and set(hashes) == set(protocol["files"])
            atomic(folder / "AUDIT.json", dict(registration=protocol, batches=hashes, by_seed=totals,
                scope=("Exposed matched pilot follow-up. All 477 questions outside the pilot. " if followup else
                       "Exposed matched pilot. Both seeds share label-independent full batches. ") + "Includes "
                      "all paid input and generated tokens, plus fallback when the short calculation does "
                      "not yield a valid option. Timings cover only the measured finalization components."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--followup-477", action="store_true")
    args = parser.parse_args()
    run(args.root, args.followup_477)
