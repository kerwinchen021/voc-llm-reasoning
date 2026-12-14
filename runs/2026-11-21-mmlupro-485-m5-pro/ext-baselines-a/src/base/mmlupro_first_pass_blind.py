"""Audit previously paid blind draws as standalone answers and validate full-batch execution."""

import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_blind_restart import CAPS, measure
from mmlupro_cap384_blind_recourse import NAME as RECOURSE
from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import grade_answer


NAME = "mmlupro-first-pass-blind-development"
HISTORICAL = ("mmlupro-blind-restart-development", RECOURSE)
GROUPS = 6


def historical(root):
    audits = (root / HISTORICAL[0] / "ACQUISITION.json", root / HISTORICAL[1] / "AUDIT.json")
    retrieved = []
    for path, attempts in zip(audits, (681, 273), strict=True):
        audit = read(path)
        state = read(path.with_name("manifest.json"))
        assert (state["status"], state["states"], state["attempts"], state["errors"]) == (
            "complete", 954, attempts, 0)
        assert state["registration"] == audit["registration"] and len(audit["batches"]) == 120
        retrieved.append(audit)
    assert retrieved[0]["batches"].keys() == retrieved[1]["batches"].keys()
    return retrieved, {str(p.relative_to(root)): portable_voc.hash_file(p) for p in audits}


def archived_rows(root, audits, source, name, ids, seed, short):
    prior, recourse = [checked_batch(root / f / "batches" / name, d["batches"][name])
                       for f, d in zip(HISTORICAL, audits, strict=True)]
    assert (prior["ids"], prior["seed"]) == (recourse["ids"], recourse["seed"]) == (ids, seed)
    assert prior["source"] == source["batch_hashes"][name]
    assert recourse["source"] == sha256(json.dumps(short, sort_keys=True).encode()).hexdigest()
    rows = []
    for a, b in zip(prior["rows"], recourse["rows"], strict=True):
        assert (a is None) != (b is None)
        rows.append(a if a is not None else b)
    return rows


def cost(receipt, cap, problem, tokenizer):
    profile = receipt["profiles"][str(cap)]
    draw = receipt["draw"]
    ids = draw["token_ids"]
    assert 0 < len(ids) <= max(CAPS)
    generated, submitted = profile["generated"], profile["submitted"]
    assert (generated, submitted) == (min(cap, len(ids)), receipt["prompt_tokens"])
    value = profile["direct_choice"]
    check = profile
    if value is None:
        check = profile["readout"]
        value = check["choice"]
        menu = options(problem["question"])
        cue = "\n\nThe numerical choices are " + ", ".join(menu)
        cue += ". Select the value best supported by the calculation. Final answer: " + r"\boxed{"
        width = {item: len(tokenizer.encode(item + "}", add_special_tokens=False).ids) for item in menu}
        prefix = generated - int(draw["finish_reason"] == "eos" and len(ids) <= cap)
        expected = submitted + prefix + len(tokenizer.encode(cue, add_special_tokens=False).ids)
        expected += len(width) * (max(width.values()) - 1)
        assert (check["generated"], check["submitted"]) == (width[value], expected)
        submitted += check["submitted"]
        generated += check["generated"]
    else:
        assert "readout" not in profile and len(ids) <= cap
    assert value in options(problem["question"])
    correct = int(grade_answer(r"\boxed{" + value + "}", problem["answer"], problem["grader"]).correct)
    assert check["correct"] == correct
    return correct, generated, submitted, value


def score_existing(base, index, q, tokenizer, recorded, raw):
    assert (recorded is not None) == ((base[index]["answer"] or {}).get("finish_reason") == "length")
    if recorded is None:
        return raw
    check_receipt(recorded, request_budget(base[index], q, tokenizer), q)
    return (recorded["correct"], recorded["base_out"] + recorded["generated"],
            recorded["base_in"] + recorded["submitted"])


def fold_groups(batches, study):
    full = [batch for batch in batches if len(batch[1]) == 8]
    group = lambda name: name.split("-", 1)[0]
    groups = sorted({group(b[0]) for b in full},
        key=lambda g: sha256(f"{NAME}|{study}|{g}".encode()).hexdigest())[:GROUPS]
    selected = [b for b in full if group(b[0]) in groups]
    assert len(selected) == 2 * GROUPS
    for key in groups:
        a, b = [batch for batch in selected if group(batch[0]) == key]
        assert a[1] == b[1] and a[2] != b[2]
    return selected


def add_result(tallies, result):
    tallies.update(n=1, correct=result[0], generated=result[1], submitted=result[2])


def run(root, physical):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    historical_audits, sources = historical(root)
    full = read(root / "mmlupro-477-full-batch-development" / "AUDIT.json")
    assert historical_audits[0]["registration"]["source"] == portable_voc.hash_file(
        root / "mmlupro-477-full-batch-development" / "AUDIT.json")
    near_path = root / NEAR / "AUDIT.json"
    near = read(near_path)
    sources[str(near_path.relative_to(root))] = portable_voc.hash_file(near_path)
    regs = {"477": REG, "485": portable_voc.CROSS} if physical else {"477": REG}
    inputs = {s: controls(root, s) for s in regs}
    tasks = {s: fold_groups(d[3], s) if physical else list(d[3]) for s, d in inputs.items()}
    seals = {s: portable_voc.hash_file(p) for s, p in regs.items()}
    plans = {s: portable_voc.verify_inputs(p, seals[s]) for s, p in regs.items()}
    scorer_path = portable_voc.source_path(plans["477"]["scorer_path"])
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(token_path))
    assert portable_voc.hash_file(token_path) == near["registration"]["tokenizer"]
    assert portable_voc.hash_file(scorer_path) == near["registration"]["scorer"]
    source_runner = Path(measure.__code__.co_filename)
    protocol = dict(registrations=seals, model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA, sources=sources,
                    scorer=portable_voc.hash_file(scorer_path), tokenizer=portable_voc.hash_file(token_path),
                    caps=list(CAPS), runner=portable_voc.hash_file(Path(__file__)),
                    blind_runner=portable_voc.hash_file(source_runner),
                    files=[f"{s}/{b[0]}" for s, jobs in tasks.items() for b in jobs])
    if not physical:
        protocol["grouping"] = "existing capped and natural states had separate decoding batches"
    folder = root / NAME
    if physical:
        folder = root / f"{NAME.removesuffix('-development')}-physical-development"
    folder.mkdir(exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(manifest) if manifest.is_file() else dict(registration=protocol, started=utc())
        recovery = folder / "RECOVERY.json"
        if prior["registration"] != protocol:
            old_runner = root / "archived-run-sources" / "mmlupro_first_pass_blind-before-batch-metadata.py"
            assert prior["registration"] == {**protocol, "runner": portable_voc.hash_file(old_runner)}
            if prior.get("status") != "complete":
                assert physical and (prior["status"], prior["states"], prior["detail"]) == (
                    "interrupted", 96, "KeyError: 'ids'")
                recovered = {p: portable_voc.hash_file(folder / p) for p in protocol["files"] if (folder / p).is_file()}
                assert len(recovered) == 12 and all(name.startswith("477/") for name in recovered)
                details = dict(previous=prior, receipts=recovered, reason="Pass batch identity directly to blind runner.")
                if recovery.is_file():
                    assert read(recovery) == details
                else:
                    atomic(recovery, details)
        if prior.get("status") == "complete":
            proof = read(folder / "AUDIT.json")
            assert proof["registration"] == prior["registration"]
            assert all(portable_voc.hash_file(folder / p) == h for p, h in proof["receipts"].items())
            return
        if recovery.is_file():
            assert all(portable_voc.hash_file(folder / p) == h for p, h in read(recovery)["receipts"].items())
        state = dict(registration=protocol, started=prior["started"], status="running", states=0,
            errors=0, target=sum(len(b[1]) for jobs in tasks.values() for b in jobs))
        atomic(manifest, state)
        try:
            totals = defaultdict(lambda: defaultdict(Counter))
            checksums = {}
            for study, jobs in tasks.items():
                _, questions, seeds, _ = inputs[study]
                if physical:
                    backend, q, bank = v60.gate.backend_for(regs[study], plans[study])
                    assert q.sha256 == portable_voc.Q_SHA and bank.keys() == questions.keys()
                    scorer = load_score_module(scorer_path)
                    warm = backend.prepare("What is two plus three?")
                    backend.generate_many([(warm, 24, 103329 + i, True) for i in range(8)])
                    (folder / study).mkdir(exist_ok=True)
                for name, ids, seed, short, base, old in jobs:
                    assert seed in seeds
                    key = f"{study}/{name}"
                    archive = checked_batch(root / NEAR / key, near["batches"][key])
                    assert (archive["ids"], archive["seed"]) == (ids, seed)
                    previous = archived_rows(root, historical_audits, full, name, ids, seed, short) if study == "477" else None
                    if physical:
                        path = folder / key
                        if not path.is_file():
                            clock = perf_counter()
                            batch = dict(ids=ids, seed=seed)
                            rows, timing = measure(backend, v60.short, scorer, bank, batch, selected=[True] * len(ids))
                            atomic(path, dict(ids=ids, seed=seed, rows=rows, timing=timing,
                                              wall_seconds=perf_counter() - clock, anchor=near["batches"][key]))
                        saved = read(path)
                        assert (saved["ids"], saved["seed"], saved["anchor"]) == (ids, seed, near["batches"][key])
                        rows = saved["rows"]
                        totals[seed]["timing"].update(saved["timing"])
                        totals[seed]["timing"]["wall_seconds"] += saved["wall_seconds"]
                        checksums[key] = portable_voc.hash_file(path)
                    else:
                        rows = previous
                    raw = reconcile(base, tokenizer)
                    early = prefix_rows(base["rows"], 448, tokenizer)
                    for i, (qid, receipt, reference, near_receipt) in enumerate(zip(ids, rows, old["rows"],
                            archive["arms"]["448"]["rows"], strict=True)):
                        assert (qid, seed) == (reference["problem_id"], reference["seed"])
                        problem = questions[qid]
                        original = reference["correct"], reference["output_tokens"], reference["input_tokens_submitted"]
                        fixed = score_existing(early, i, problem, tokenizer, near_receipt, raw[i])
                        tally = totals[seed]
                        add_result(tally["original70"], original)
                        add_result(tally["fixed_448"], fixed)
                        for cap in CAPS:
                            result = cost(receipt, cap, problem, tokenizer)
                            report = tally[f"blind_{cap}"]
                            add_result(report, result)
                            report.update(improved_vs_448=int(result[0] > fixed[0]),
                                          regressed_vs_448=int(result[0] < fixed[0]))
                            if physical and previous is not None:
                                old_cost = cost(previous[i], cap, problem, tokenizer)
                                report.update(changed_after_regrouping=int(result[3] != old_cost[3]),
                                    correct_changed_after_regrouping=int(result[0] != old_cost[0]))
                    state.update(states=state["states"] + len(ids), updated=utc())
                    atomic(manifest, state)
                    if physical:
                        print(study, name, state["states"], state["target"], flush=True)
                if physical:
                    del backend
            assert state["states"] == state["target"] == (192 if physical else 954)
            atomic(folder / "AUDIT.json", dict(registration=protocol, by_seed=totals, receipts=checksums,
                scope=("Physical full-batch short-solve pilot. " if physical else
                       "Existing measured blind receipts, previously generated on separate subsets. ") +
                      "First-pass accounting omits the historical incumbent because the solver was blinded "
                      "to it. The 112 profile is cut from a paid 224 draw; end-to-end pilot timing includes "
                      "both profile readouts. Fixed 448 and Original70 are paired historical controls."))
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
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    run(args.root, args.physical)
