"""Measure an independently prompted second cheap calculation on the frozen development pilot."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import fcntl
from pathlib import Path
import sys
from time import perf_counter

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_bounded_correction import proposal
from mmlupro_cap512_live_gate import choose_values
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import NAME as FIRST, add_result, cost
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value
from voc_baseline.inference import derived_seed


NAME = "mmlupro-first-pass-blind-pair-development"
FIRST_CAP = 224
CAP = 192
PROMPT = ("Find the single requested quantity. Write an equation using the given quantities, "
          "substitute the numbers, and check that the unit and scale are right. "
          "End with just the numerical value enclosed in " + r"\boxed{}" + ".")


def measure(backend, short, scorer, bank, ids, seed):
    sampling = replace(backend.sampling, temperature=0.)
    problems = [bank[qid] for qid in ids]
    requests = [(backend.prepare_control(stem(p.question) + "\n\n" + PROMPT), CAP,
                 derived_seed(seed, p.id, NAME), sampling) for p in problems]
    started = perf_counter()
    draws = backend.generate_to_box(requests)
    decode = perf_counter() - started
    result, unresolved = [], []
    for p, request, draw in zip(problems, requests, draws, strict=True):
        choices = options(p.question)
        chosen = proposal(short.complete_box(draw.text) or "", choices)
        profile = dict(direct_choice=chosen, generated=len(draw.token_ids),
                       submitted=len(request[0]), correct=None)
        result.append(dict(draw=asdict(draw), prompt_tokens=len(request[0]), profiles={str(CAP): profile}))
        if chosen is not None:
            profile["correct"] = int(short.score(p, r"\boxed{" + chosen + "}"))
            continue
        visible = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
        cue = "\n\nThe numerical choices are " + ", ".join(choices)
        cue += ". Select the value best supported by the calculation. Final answer: " + r"\boxed{"
        unresolved.append((profile, p, request[0] + visible + backend.encode(cue), choices))
    clock = perf_counter()
    decisions = choose_values(backend, scorer, [(ctx, menu) for _, _, ctx, menu in unresolved])
    for (profile, problem, _, _), reply in zip(unresolved, decisions, strict=True):
        chosen = reply["value"]
        profile["readout"] = dict(choice=chosen, margin=reply["margin"], generated=reply["generated"],
                                  submitted=reply["submitted"],
                                  correct=int(short.score(problem, r"\boxed{" + chosen + "}")))
    return result, dict(decode=decode, readout=perf_counter() - clock)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    first = root / f"{FIRST.removesuffix('-development')}-physical-development"
    first_path = first / "AUDIT.json"
    proof, previous = read(first_path), read(first / "manifest.json")
    assert (previous["status"], previous["states"], previous["errors"]) == ("complete", 192, 0)
    assert proof["registration"] == previous["registration"] and len(proof["receipts"]) == 24
    regs = {"477": REG, "485": portable_voc.CROSS}
    seals = {s: portable_voc.hash_file(p) for s, p in regs.items()}
    plans = {s: portable_voc.verify_inputs(p, seals[s]) for s, p in regs.items()}
    scorer_path = portable_voc.source_path(plans["477"]["scorer_path"])
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert seals == proof["registration"]["registrations"]
    assert portable_voc.hash_file(scorer_path) == proof["registration"]["scorer"]
    assert portable_voc.hash_file(tokenizer_path) == proof["registration"]["tokenizer"]
    protocol = dict(first=portable_voc.hash_file(first_path), runners=portable_voc.hash_file(Path(__file__)),
                    model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA, cap=CAP, prompt=PROMPT,
                    original=seals, files=sorted(proof["receipts"]))
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        persisted = read(manifest) if manifest.is_file() else dict(registration=protocol, started=utc())
        assert persisted["registration"] == protocol
        if persisted.get("status") == "complete":
            audit = read(folder / "AUDIT.json")
            assert audit["registration"] == protocol
            assert all(portable_voc.hash_file(folder / p) == h for p, h in audit["receipts"].items())
            return
        state = dict(registration=protocol, status="running", started=persisted["started"],
                     states=0, target=192, errors=0)
        atomic(manifest, state)
        try:
            scorer = load_score_module(scorer_path)
            totals, receipts = defaultdict(lambda: defaultdict(Counter)), {}
            for study, reg in regs.items():
                _, questions, _, batches = controls(root, study)
                backend, q, bank = v60.gate.backend_for(reg, plans[study])
                assert q.sha256 == portable_voc.Q_SHA and bank.keys() == questions.keys()
                warm = backend.prepare("What is two plus three?")
                backend.generate_many([(warm, 24, 103329 + i, True) for i in range(8)])
                (folder / study).mkdir(exist_ok=True)
                for name, ids, seed, _, _, old in batches:
                    key = f"{study}/{name}"
                    if key not in proof["receipts"]:
                        continue
                    target = folder / key
                    archived = checked_batch(first / key, proof["receipts"][key])
                    assert (ids, seed) == (archived["ids"], archived["seed"])
                    if not target.is_file():
                        rows, clock = measure(backend, v60.short, scorer, bank, ids, seed)
                        atomic(target, dict(ids=ids, seed=seed, rows=rows, seconds=clock, anchor=proof["receipts"][key]))
                    receipt = read(target)
                    assert (ids, seed, proof["receipts"][key]) == (receipt["ids"], receipt["seed"], receipt["anchor"])
                    total = totals[seed]
                    total["second_pass_seconds"].update(receipt["seconds"])
                    for qid, primary, alternate, reference in zip(ids, archived["rows"], receipt["rows"],
                            old["rows"], strict=True):
                        assert (qid, seed) == (reference["problem_id"], reference["seed"])
                        baseline = reference["correct"], reference["output_tokens"], reference["input_tokens_submitted"]
                        earlier = cost(primary, FIRST_CAP, questions[qid], tokenizer)
                        extra = cost(alternate, CAP, questions[qid], tokenizer)
                        agree = numeric_value(earlier[3]) == numeric_value(extra[3])
                        bold = primary["profiles"][str(FIRST_CAP)]["direct_choice"] is not None
                        new_bold = alternate["profiles"][str(CAP)]["direct_choice"] is not None
                        both = (earlier[1] + extra[1], earlier[2] + extra[2])
                        voted = extra if new_bold and not bold else earlier
                        for arm, row in (("original70", baseline), ("blind_224", earlier), ("second_192", extra),
                            ("prefer_box", (voted[0], *both)), ("best_observed_choice", (max(earlier[0], extra[0]), *both))):
                            add_result(total[arm], row)
                        total["pair"].update(agrees=int(agree), agree_correct=int(agree and earlier[0]),
                            disagrees=int(not agree), neither_correct=int(not earlier[0] and not extra[0]),
                            second_repairs=int(extra[0] > earlier[0]), second_harms=int(extra[0] < earlier[0]),
                            prefers_second=int(voted is extra))
                    receipts[key] = portable_voc.hash_file(target)
                    state.update(states=state["states"] + len(ids), updated=utc())
                    atomic(manifest, state)
                    print(study, name, state["states"], state["target"], flush=True)
                del backend
            assert state["states"] == state["target"] and set(receipts) == set(protocol["files"])
            atomic(folder / "AUDIT.json", dict(registration=protocol, by_seed=totals, receipts=receipts,
                scope="Matched physical development pilot. The first 224-token and second 192-token prompts "
                      "both hide answer choices during decoding. The second prompt receives no first-draft text. "
                      "The pair pays both attempts, including scored input and output. The oracle uses the "
                      "correct answer only to bound the best possible selection on the recorded options."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
