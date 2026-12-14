"""Run the frozen batch-budget candidate against Original70 on exposed paired batches."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation import commit_pair
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_prompt_native_joint import CANDIDATE, OPTIONS
from mmlupro_prompt_native_live import collect
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


DEPENDENCIES = ("mmlupro_prompt_native_joint.py", "mathbench_transfer_fit.py", "mathbench_route_development.py",
                "mmlupro_blind_restart.py", "mmlupro_bounded_correction.py", "mmlupro_cap512_live_gate.py",
                "mmlupro_cap512_raw_readout.py", "mmlupro_exact_correction.py", "mmlupro_route_confirmation.py",
                "mmlupro_cap512_frozen_gate.py", "mmlupro_cap512_retry_risk.py",
                "mmlupro_cap512_joint_routing.py")


def sample(dev):
    grouped = defaultdict(list)
    for name, rows in dev.items():
        if len(rows) == 8:
            grouped[name.rsplit("-", 1)[0]].append(name)
    for names in grouped.values():
        assert len(names) == 2 and [r["id"] for r in dev[names[0]]] == [r["id"] for r in dev[names[1]]]
    uncovered = set(OPTIONS)
    selected = []

    def choose(choices):
        def priority(g):
            paths = {row["entry_action"] for name in grouped[g] for row in dev[name]}
            return -len(paths & uncovered), sha256(g.encode()).hexdigest()
        group = min(choices, key=priority)
        selected.append(group)
        for name in grouped[group]:
            uncovered.difference_update(row["entry_action"] for row in dev[name])

    for study in ("477", "485"):
        for _ in range(2):
            choose([g for g in grouped if g.startswith(f"{study}/") and g not in selected])
    while uncovered:
        choices = [g for g, names in grouped.items() if g not in selected and any(
            row["entry_action"] in uncovered for n in names for row in dev[n])]
        if not choices:
            break
        choose(choices)
    return [name for group in selected for name in sorted(grouped[group])]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    folder = root / CANDIDATE
    audit_path = folder / "AUDIT.json"
    audit = read(audit_path)
    assert audit["held_assessment_ready"] and audit["prediction_replay_states"] == 1924
    assert all(portable_voc.hash_file(folder / p) == h for p, h in audit["products"].items())
    weights_path = folder / "FULL_DEV_WEIGHTS.json"
    weights, dev = read(weights_path), read(folder / "DEV_DECISIONS.json")
    assert weights["sklearn_version"] == version("scikit-learn")
    regs = {"477": REG, "485": portable_voc.CROSS}
    registrations = {study: portable_voc.hash_file(p) for study, p in regs.items()}
    plans = {study: portable_voc.verify_inputs(p, registrations[study]) for study, p in regs.items()}
    assert plans["477"]["original"] == plans["485"]["original"]
    scorer_path = portable_voc.source_path(plans["477"]["scorer_path"])
    runtime = Path(collect.__code__.co_filename).resolve()
    chosen = sample(dev)
    dep = {str(runtime.with_name(name)): portable_voc.hash_file(runtime.with_name(name)) for name in DEPENDENCIES}
    binding = dict(candidate_sha256=portable_voc.hash_file(weights_path), live_runner_sha256=portable_voc.hash_file(runtime),
        development_report_sha256=portable_voc.hash_file(audit_path), development_registrations=registrations,
        runtime_dependencies=dep, scorer_sha256=portable_voc.hash_file(scorer_path), batch_selection=chosen)
    receipts = folder / "runtime-preflight"
    receipts.mkdir(exist_ok=True)
    state_path = receipts / "manifest.json"
    with (receipts / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read(state_path) if state_path.exists() else dict(started=utc(), binding=binding, receipts={})
        assert old["binding"] == binding
        ledger = dict(old["receipts"])
        if old.get("status") == "complete":
            assert read(folder / "RUNTIME_CHECK.json")["batches"] == ledger
            assert all(portable_voc.hash_file(receipts / p) == h for p, h in ledger.items())
            return
        state = dict(binding=binding, receipts=ledger, started=old["started"], states=0,
                     target=sum(len(dev[k]) for k in chosen), errors=0, status="running")
        atomic(state_path, state)
        try:
            scorer = load_score_module(scorer_path)
            totals = defaultdict(lambda: defaultdict(Counter))
            touched = Counter()
            for study, reg in regs.items():
                _, questions, seeds, batches = controls(root, study)
                available = {n: (ids, s) for n, ids, s, _, _, _ in batches}
                backend, q, bank = v60.gate.backend_for(reg, plans[study])
                assert q.sha256 == portable_voc.Q_SHA and bank.keys() == questions.keys()
                prompt = backend.prepare("What is two plus three?")
                backend.generate_many([(prompt, 24, 103329 + i, True) for i in range(8)])
                (receipts / study).mkdir(exist_ok=True)
                for i, key in enumerate(chosen):
                    cohort, name = key.split("/")
                    if study != cohort:
                        continue
                    ids, seed = available[name]
                    reference = dev[key]
                    assert ids == [a["id"] for a in reference]
                    assert seed in seeds and all(a["seed"] == seed for a in reference)
                    pairs = [(bank[qid], seed) for qid in ids]
                    subjects = [{field: questions[qid][field] for field in ("question", "category")} for qid in ids]
                    order = ["original70", "candidate"]
                    group = i // 2
                    if (group + list(seeds).index(seed)) % 2:
                        order.reverse()
                    expected = dict(ids=ids, seed=seed, order=order, registration=binding)

                    def perform(arm):
                        if arm == "original70":
                            return baseline(backend, q, v60, pairs)
                        return collect(backend, q, v60, plans["477"], scorer, pairs, subjects, weights, 0)

                    path = receipts / key
                    ledger[key] = commit_pair(path, expected, ledger.get(key), perform, bank, parent.regrade, atomic)
                    receipt = read(path)
                    total = totals[seed]
                    for arm, rows in receipt["arms"].items():
                        correct, costs, _, _ = check_arm(rows, ids, seed, arm, bank, parent.regrade)
                        total[arm].update(n=len(ids), correct=sum(correct), **costs)
                    result = receipt["arms"]["candidate"]
                    for metric in ("generated", "submitted", "decode_requests"):
                        assert result[metric] == sum(p[metric] for p in result["policy_paths"].values())
                    for actual, archived in zip(result["rows"], reference, strict=True):
                        assert actual["entry_action"] == archived["entry_action"], key
                        touched[actual["entry_action"]] += 1
                        total["differences"]["correctness"] += int(actual["correct"] != archived["correct"])
                        total["archived"].update(correct=archived["correct"], generated=archived["generated"],
                                                 submitted=archived["submitted"])
                    state.update(states=state["states"] + len(ids), updated=utc())
                    atomic(state_path, state)
                    print(key, state["states"], state["target"], flush=True)
                del backend
            assert state["states"] == state["target"] and set(ledger) == set(chosen)
            atomic(folder / "RUNTIME_CHECK.json", dict(**binding, checks=totals, batches=ledger, paths=touched,
                verified_entry_actions=state["states"], finished=utc(),
                scope="Paired live development smoke. Full batches were selected for coverage of frozen "
                      "entry branches. Sub-batch regrouping can alter generation; matched historical "
                      "costs and actual physical costs are reported separately. Each arm is timed "
                      "after model load and warm-up."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(state_path, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
