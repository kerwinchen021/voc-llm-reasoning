"""Measure frozen-model actions that reuse the numerical draft on development data."""

from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_bounded_correction import proposal
from mmlupro_route_confirmation import REG, options
import portable_voc


CAPS = {"resume": 224, "check_draft": 128}
JOB = "mmlupro-draft-actions-v1"


def make_requests(backend, short, pairs, rows, action):
    from voc_baseline.inference import derived_seed
    from voc_controller.state import State

    sampling = replace(backend.sampling, temperature=0.)
    requests, slots = [], []
    for i, ((problem, seed), row) in enumerate(zip(pairs, rows, strict=True)):
        draft = row["answer"]
        if draft is None or (action == "resume" and draft["finish_reason"] != "length"):
            continue
        context = short.complete_state_input(backend, State.from_dict(row["state"]))
        tokens = draft["token_ids"]
        if draft["finish_reason"] == "eos":
            tokens = tokens[:-1]
        context += tokens
        allowed = options(problem.question)
        if action == "check_draft":
            stated = proposal(row["accepted"], allowed)
            instruction = "\n\nCheck the calculation above for the first substantive error."
            if stated is not None:
                instruction += f" The current selected value is {stated}."
            instruction += r" Recalculate the critical step and give the numerical choice in \boxed{}:"
            context += backend.encode(instruction)
        requests.append((context, CAPS[action], derived_seed(seed, problem.id, JOB+":"+action), sampling))
        slots.append((i, problem, allowed))
    return requests, slots


def measure(backend, short, scorer, pairs, rows, action):
    requests, slots = make_requests(backend, short, pairs, rows, action)
    start = perf_counter()
    draws = backend.generate_to_box(requests)
    pending, data = [], [None] * len(rows)
    for (i, problem, allowed), request, draw in zip(slots, requests, draws, strict=True):
        text = draw.text
        if action == "resume":
            joint = rows[i]["answer"]["token_ids"] + draw.token_ids
            text = backend.tokenizer.decode(joint, skip_special_tokens=True)
        boxed = short.complete_box(text)
        chosen = proposal(boxed, allowed) if boxed else None
        result = dict(submitted=len(request[0]), generated=len(draw.token_ids),
                      complete=chosen is not None, choice=chosen, finish=draw.finish_reason)
        data[i] = result
        if chosen is not None:
            result["correct"] = int(short.score(problem, r"\boxed{" + chosen + "}"))
        elif action == "check_draft":
            cue = backend.encode("\n\nChoose the supported numerical value. Final answer: " + r"\boxed{")
            tokens = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
            context = request[0] + tokens + cue
            values = [backend.encode(o + "}") for o in allowed]
            pending.append((result, problem, (context, values, allowed, 0)))
    for (result, problem, case), (chosen, margin, charged) in zip(
        pending, scorer(backend, [case for _, _, case in pending]), strict=True,
    ):
        context, values, _, _ = case
        result.update(choice=chosen, margin=margin,
                      correct=int(short.score(problem, r"\boxed{" + chosen + "}")))
        result["submitted"] += len(context) + len(values) * (max(map(len, values)) - 1)
        result["generated"] += charged
    return data, perf_counter() - start


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    reference = root / "mmlupro-477-route-confirmation"
    source = root / "mmlupro-477-full-batch-development"
    destination = root / "mmlupro-draft-actions-development"
    (destination / "batches").mkdir(parents=True, exist_ok=True)
    manifest = destination / "manifest.json"
    with (destination / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = read(source / "AUDIT.json")
        registration = portable_voc.hash_file(REG)
        plan = portable_voc.verify_inputs(REG, registration)
        scorer_path = Path(plan["scorer_path"])
        protocol = dict(registration=registration, caps=CAPS,
                        runner=portable_voc.hash_file(Path(__file__)), model=portable_voc.MODEL_SHA,
                        q=portable_voc.Q_SHA, scorer=portable_voc.hash_file(scorer_path),
                        primary=portable_voc.hash_file(source / "AUDIT.json"),
                        reference=portable_voc.hash_file(reference / "AUDIT.json"))
        status = dict(registration=protocol, status="running", started=utc(), states=0,
                      target=954, calls={arm: 0 for arm in CAPS}, errors=0)
        if manifest.exists():
            old = read(manifest)
            assert old["registration"] == protocol and old["started"]
            status["started"] = old["started"]
        atomic(manifest, status)
        hashes, timings = {}, dict.fromkeys(CAPS, 0.)
        seen = set()
        try:
            backend, q, bank = v60.gate.backend_for(REG, plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            scorer = load_score_module(scorer_path)
            for index, (name, digest) in enumerate(sorted(audit["batch_hashes"].items())):
                path = source / "batches" / name
                assert portable_voc.hash_file(path) == digest
                batch = read(path)
                ids, seed, rows = (batch[key] for key in ("ids", "seed", "rows"))
                pairs = [(bank[qid], seed) for qid in ids]
                assert all((qid, seed) == (row["id"], row["seed"]) for qid, row in zip(ids, rows, strict=True))
                assert not seen.intersection((qid, seed) for qid in ids)
                seen.update((qid, seed) for qid in ids)
                target = destination / "batches" / name
                if not target.exists():
                    order = list(CAPS) if index % 2 == 0 else list(reversed(CAPS))
                    results = {arm: measure(backend, v60.short, scorer, pairs, rows, arm) for arm in order}
                    atomic(target, dict(ids=ids, seed=seed, source=digest, arms=results, order=order))
                saved = read(target)
                assert (saved["ids"], saved["seed"], saved["source"]) == (ids, seed, digest)
                for arm, (outputs, seconds) in saved["arms"].items():
                    timings[arm] += seconds
                    for output, (problem, _), row in zip(outputs, pairs, rows, strict=True):
                        eligible = row["answer"] is not None and (
                            arm == "check_draft" or row["answer"]["finish_reason"] == "length")
                        assert (output is not None) == eligible
                        if output is not None:
                            status["calls"][arm] += 1
                            assert output["generated"] > 0 and output["submitted"] > 0
                            if output["choice"] is not None:
                                assert output["correct"] == v60.short.score(problem, r"\boxed{" + output["choice"] + "}")
                hashes[name] = portable_voc.hash_file(target)
                status.update(states=len(seen), updated=utc())
                atomic(manifest, status)
                print(json.dumps({k: status[k] for k in ("states", "calls")}), flush=True)
            assert len(seen) == status["target"]
            atomic(destination / "ACQUISITION.json", dict(registration=protocol, batches=hashes,
                   calls=status["calls"], component_seconds=timings, finished=utc()))
            status["status"] = "complete"
        except BaseException as error:
            status.update(status="interrupted", errors=1, error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"] = utc()
            atomic(manifest, status)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
