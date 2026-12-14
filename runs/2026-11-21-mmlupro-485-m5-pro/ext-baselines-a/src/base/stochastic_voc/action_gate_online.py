"""Deploy frozen deterministic and randomized gates on new paired questions."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
from time import perf_counter

from stochastic_voc.action_gate import JOB, PRIOR, ROOT, decide
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, choose, utc
from stochastic_voc.data import digest, write
from stochastic_voc.matched_randomness_online import BATCH, IDENTITY, execute_batch, grade_all
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted_online import checkpoint, standard_record
from stochastic_voc.verify_distill_online import valid
from stochastic_voc.verify_finalize_online import finalizations
from stochastic_voc.verify_gate_bridge import ORIGINAL, verify_inputs
from stochastic_voc.verify_grounded_answer import check_grounded
from stochastic_voc.verify_proof_online import scored
from stochastic_voc.verify_tail_online import CAP, REASON_CAP, TEMPERATURE, original_pass, restart_payload
from voc_baseline.inference import derived_seed
from voc_controller.evaluate import preflight
from voc_controller.pipeline import initialize, read_jsonl
from voc_controller.state import eligible


COHORT = 128
SEEDS = (96233, 96259)
GATED = ("deterministic", "randomized")
COMMON = (*GATED, "greedy", "softmax-c2", "stop")
ALL = (*COMMON, "original70", "v19")
SLATE = ROOT.with_name(JOB + "-slate")
GATE = ROOT / "frozen" / "GATE.json"
ORIGINAL_SHA = "frozen from the prior v19 registration"
V19 = ROOT.with_name("verify-grounded-online-v19") / "REGISTRATION.json"


def register():
    prior = verify_inputs(PRIOR, digest(PRIOR))
    gate = json.loads(GATE.read_text())
    assert gate["checkpoint"] == prior["checkpoint"] and not gate["original_q_modified"]
    old = json.loads(V19.read_text())
    original_sha = old["sha256"][str(ORIGINAL)]
    assert digest(ORIGINAL) == original_sha
    slate = SLATE / f"cohort{COHORT}.jsonl"
    exposure = SLATE / "EXPOSURE_AUDIT.json"
    ids = [row["id"] for row in read_jsonl(slate)]
    assert ids == json.loads(exposure.read_text())["ids"] and len(set(ids)) == COHORT
    assert not set(ids) & set(gate["train_question_ids"])
    run, controller = ROOT / "run.json", ROOT / "controller.json"
    config = json.loads(PRIOR.with_name("run.json").read_text())
    config.update(name=JOB, seeds=list(SEEDS))
    config["data"].update(path=f"../{SLATE.name}/{slate.name}", limit=None)
    write(run, config)
    write(controller, json.loads(PRIOR.with_name("controller.json").read_text()))
    source = {name for name in prior["sha256"] if name.endswith(".py")}
    source.update(str(p) for p in Path("stochastic_voc").rglob("*.py"))
    source.update(str(p) for package in ("voc_baseline", "voc_controller") for p in Path(package).glob("*.py"))
    artifacts = [run, controller, slate, exposure, PRIOR, V19, GATE, GATE.with_name("DEVELOPMENT.json"),
                 Path(prior["checkpoint"]["path"]), ORIGINAL]
    source.update(map(str, artifacts))
    plan = dict(job=JOB, created_utc=utc(), gate_path=str(GATE), checkpoint=gate["checkpoint"],
                original=dict(path=str(ORIGINAL), sha256=original_sha), policies=prior["policies"],
                batch_size=BATCH, question_ids=ids, seeds=list(SEEDS), arms=ALL,
                no_q_retraining=True, validation_outcomes_generated=False,
                confirm80_sealed=True,
                accuracy_target_absolute=.001, output_saving_target=.50,
                primary="Randomized vs deterministic expected accuracy at the lower of their actual mean wall times. Match by mixing complete slower arm and STOP anchor batches using measured time only.",
                controls="Also estimate both gates, greedy and fixed Softmax at their shared feasible timing when it exists. Check both gates at actually measured complete generated tokens vs original70. v19 is a separately executed short-path control.",
                mechanism="First seed only, acquire independent same-seed eligible action pairs when greedy chooses CONTINUE or VERIFY is feasible. These audit-only calls are excluded from policy time.",
                expansion="No multi-model test unless target accuracy is met against original70 with lower bound above zero and both seed point effects positive, output meets saving target, and matched-time randomization has positive paired accuracy effects with an interval above zero.",
                sha256={name:digest(name) for name in sorted(source)})
    registration = ROOT / "REGISTRATION.json"
    if registration.exists():
        raise FileExistsError(registration)
    write(registration, plan)
    print(digest(registration))


def old_selector(backend, router, states, problems, seed):
    adjusted = [replace(state, remaining=4608) for state in states]
    calls = {}
    for index, state in enumerate(adjusted):
        action = router.predict(state, eligible(state, 512, 4096))[0]
        online_seed = derived_seed(seed, state.id, JOB + "-original-action")
        calls[index] = (state, action, online_seed)
    raw = execute_batch(backend, calls, 512, 4096, ("STOP", "CONTINUE", "VERIFY", "RESTART"))
    return raw, adjusted


def v19_path(backend, router, batch):
    first_states = checkpoint(backend, batch, REASON_CAP)
    native = backend.sampling
    backend.sampling = replace(native, temperature=TEMPERATURE)
    try:
        first = finalizations(backend, batch, first_states, JOB + "-v19-answer", CAP)
    finally:
        backend.sampling = native
    proofs = [check_grounded(p.question, answer["text"]) for (p, _), answer in zip(batch, first, strict=True)]
    retry_ids = [i for i, (proof, answer) in enumerate(zip(proofs, first, strict=True))
                 if not valid(proof["text"] if proof else answer["text"])]
    retry_batch = [(batch[i][0], derived_seed(batch[i][1], batch[i][0].id, JOB + "-v19-restart"))
                   for i in retry_ids]
    retry_states, retry = original_pass(backend, router, retry_batch, JOB + "-v19-restart") if retry_ids else ([], {})
    attempts = {i: (retry_states[j], retry.get(j)) for j, i in enumerate(retry_ids)}
    fallback_ids = [i for i in retry_ids if not valid(restart_payload(attempts[i][1])["text"])]
    fallback_batch = [batch[i] for i in fallback_ids]
    base_states, base = original_pass(backend, router, fallback_batch, JOB + "-v19-fallback") if fallback_ids else ([], {})
    fallback = {i: standard_record(base[j], base_states[j], "original70") for j, i in enumerate(fallback_ids)}
    return first_states, first, proofs, attempts, fallback


def grade_v19(result, batch):
    states, first, proofs, attempts, fallback = result
    records = []
    for i, (problem, seed) in enumerate(batch):
        retry_state, retry = attempts.get(i, (None, None))
        payload = restart_payload(retry) if i in attempts else None
        selected, _, before, checked = scored(problem, fallback.get(i), states[i], first[i], proofs[i],
                                               retry_state, payload)
        records.append(dict(selected, index=i, problem_id=problem.id, seed=seed,
                            proof_applied=proofs[i] is not None, before=before["correct"], checked=checked["correct"],
                            full_output=selected["full_generated_tokens"], full_input=selected["input_tokens_submitted"]))
    return records


def run_batch(backend, pairs, group, seed, plan, gate, adapter, original, config, spec, commits):
    started = perf_counter()
    states = checkpoint(backend, pairs, spec["checkpoints"][0])
    prefix_wall = perf_counter() - started
    if any(s.finish_reason == "eos" for s in states):
        raise ValueError("A prefix ended before reaching an actionable checkpoint")
    states = [replace(s, remaining=spec["remaining_tokens"]) for s in states]
    started = perf_counter()
    allowed = [eligible(s, spec["step_tokens"], config.answer_budget, spec["actions"]) for s in states]
    eligibility_wall = perf_counter() - started
    choices, choice_wall = {}, {}
    for name in COMMON:
        started = perf_counter()
        if name in GATED:
            choices[name] = [decide(gate, adapter, s, a, name == "randomized")
                             for s, a in zip(states, allowed, strict=True)]
        else:
            choices[name] = [choose(plan["policies"][name], adapter, s, a, seed, JOB + "-choice")
                             for s, a in zip(states, allowed, strict=True)]
        choice_wall[name] = perf_counter() - started
    run_order = list(ALL)
    random.Random(derived_seed(seed, str(group), JOB + "-order")).shuffle(run_order)
    online_seeds = [derived_seed(seed, s.id, JOB + "-online") for s in states]
    reference_seeds = [derived_seed(seed, s.id, JOB + "-independent") for s in states]
    committed = dict(group=group, seed=seed, states=[s.to_dict() for s in states], allowed=allowed,
                     choices=choices, online_seeds=online_seeds, reference_seeds=reference_seeds,
                     order=run_order, committed_utc=utc())
    append(commits, committed)
    questions = [p for p, _ in pairs]
    arms = {}
    for name in run_order:
        started = perf_counter()
        if name == "original70":
            original_results, original_states = old_selector(backend, original, states, questions, seed)
            wall = perf_counter() - started
            records = grade_all(original_results, questions, original_states)
            total = prefix_wall + wall
        elif name == "v19":
            output = v19_path(backend, original, pairs)
            wall = perf_counter() - started
            records = grade_v19(output, pairs)
            total = wall
        else:
            calls = {i: (s, choices[name][i]["action"], online_seeds[i]) for i, s in enumerate(states)}
            raw = execute_batch(backend, calls, spec["step_tokens"], config.answer_budget, spec["actions"])
            wall = perf_counter() - started
            records = grade_all(raw, questions, states)
            total = prefix_wall + eligibility_wall + choice_wall[name] + wall
        arms[name] = dict(selected=records, run_wall_s=wall, total_wall_s=total)
    references = []
    if seed == plan["seeds"][0]:
        for action in spec["actions"]:
            calls = {(i, 0, action): (s, action, reference_seeds[i]) for i, (s, opt) in enumerate(
                zip(states, allowed, strict=True)) if action in opt and (
                    "VERIFY" in opt or choices["greedy"][i]["action"] == "CONTINUE"
                )}
            raw = execute_batch(backend, calls, spec["step_tokens"], config.answer_budget, spec["actions"])
            references.extend(grade_all(raw, questions, states))
    return dict(group=group, seed=seed, prefix_wall_s=prefix_wall, eligibility_wall_s=eligibility_wall,
                choice_wall_s=choice_wall, arms=arms, reference=references, finished_utc=utc())


def collect(reg, sha, output, deadline, *, construct=initialize, runtime_fields=IDENTITY, groups=None):
    plan = verify_inputs(reg, sha)
    assert plan["job"] == JOB and plan["no_q_retraining"] and not plan["validation_outcomes_generated"]
    fit, old = plan["checkpoint"], plan["original"]
    adapter = FrozenQAdapter(fit["path"], expected_sha256=fit["sha256"])
    original = FrozenQAdapter(old["path"], expected_sha256=old["sha256"])
    frozen = json.loads(Path(plan["gate_path"]).read_text())
    config, spec, problems, backend, dest, manifest = construct(reg.with_name("controller.json"), output, JOB,
        preflight=lambda c, s, p: preflight(adapter.model, c, s, p))
    source = adapter.artifact["collection_manifest"]["model"]
    assert not backend.fixture_only and all(backend.metadata[k] == source[k] for k in runtime_fields)
    assert {p.id for p in problems} == set(plan["question_ids"]) and list(config.seeds) == plan["seeds"]
    assert tuple(plan["arms"]) == ALL and plan["batch_size"] == BATCH
    bank = {p.id: p for p in problems}
    count = len(bank) // BATCH
    groups = list(range(count)) if groups is None else list(groups)
    assert len(set(groups)) == len(groups) and all(0 <= group < count for group in groups)
    manifest.update(status="running", registration_sha256=sha, completed_states=0, completed_forks=0, 
                    completed_batches=0, reference_forks=0, errors=0, groups=groups)
    write(dest / "manifest.json", manifest)
    try:
        warm = backend.prepare("What is the sum of two and three?")
        backend.generate_many([(warm, 32, 99131 + i, True) for i in range(BATCH)])
        with (dest / "commitments.jsonl").open("x") as commits, (dest / "batches.jsonl").open("x") as results:
            for group in groups:
                questions = plan["question_ids"][group * BATCH:(group+1) * BATCH]
                for seed in plan["seeds"]:
                    check_deadline(deadline)
                    result = run_batch(backend, [(bank[q], seed) for q in questions], group, seed,
                                       plan, frozen, adapter, original, config, spec, commits)
                    append(results, result)
                    manifest["completed_states"] += len(questions)
                    manifest["completed_forks"] += len(ALL) * len(questions)
                    manifest["completed_batches"] += 1
                    manifest["reference_forks"] += len(result["reference"])
                    write(dest / "manifest.json", manifest)
                    print(json.dumps({k:manifest[k] for k in ("completed_states","completed_forks","reference_forks")}),
                          flush=True)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="interrupted", errors=1, failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_utc"] = utc()
        write(dest / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deadline", type=float)
    options = parser.parse_args()
    if options.register:
        register()
    else:
        collect(options.registration, options.sha256, options.output, options.deadline)
