"""Measure the CPU schedule action with a real fallback against Original70."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_native_live import collect as model_collect
from mmlupro_route_confirmation import BATCH, REG, SEEDS
from mmlupro_v60_submitted_audit import read
from tabmwp_schedule_route import collect as schedule_collect
from tabmwp_schedule_tool_development import propose
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "tabmwp-schedule-hybrid-development-v1"
QUESTIONS = 48
ARMS = ("original70", "hybrid")


def check_hybrid(body, ids, seed, bank):
    generated, submitted, requests = (body[key] for key in ("generated", "submitted", "decode_requests"))
    assert all(type(value) is int and value >= 0 for value in (generated, submitted, requests))
    assert isfinite(body["seconds"]) and body["seconds"] >= body["parser_seconds"] >= 0
    paths = body["policy_paths"]
    assert all(sum(path[key] for path in paths.values()) == body[key]
               for key in ("generated", "submitted", "decode_requests"))
    hits = []
    cpu_hits = []
    for key, row in zip(ids, body["rows"], strict=True):
        assert (row["id"], row["seed"]) == (key, seed)
        problem = bank[key]
        rule = propose(problem.question)
        is_cpu = row["entry_action"] == "schedule_cpu"
        assert is_cpu == (rule is not None)
        correct = int(grade_answer(row["answer"], problem.answer, problem.grader).correct)
        assert correct == row["correct"]
        if rule is not None:
            value, name = rule
            assert row["answer"] == r"\boxed{" + str(value) + "}" and row["schedule_rule"] == name
            cpu_hits.append(correct)
        hits.append(correct)
    assert len(cpu_hits) == body["schedule_resolved"]
    assert len(hits) - len(cpu_hits) == body["fallback_rows"]
    assert all((value > 0) == bool(body["fallback_rows"]) for value in (generated, submitted, requests))
    if cpu_hits:
        assert paths["schedule_cpu"] == dict(generated=0, submitted=0, decode_requests=0,
                                             seconds=body["parser_seconds"])
    return hits, dict(n=len(hits), correct=sum(hits), generated=generated, submitted=submitted,
                      seconds=body["seconds"], parser_seconds=body["parser_seconds"],
                      schedule_resolved=len(cpu_hits), schedule_correct=sum(cpu_hits),
                      fallback_rows=body["fallback_rows"], fallback_correct=sum(hits)-sum(cpu_hits))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    root = root.resolve()
    holdout = root / "tabmwp-schedule-tool-holdout"
    holdout_registration = holdout / "REGISTRATION.json"
    held = read(holdout_registration)
    source = holdout / held["cohort"]
    assert portable_voc.hash_file(source) == held["cohort_sha256"]
    assert held["author_split_verified"] == "dev" and held["model_run"] is False
    assert portable_voc.hash_file(Path(propose.__code__.co_filename)) == held["frozen_action_sha256"]
    pool = list(map(json.loads, source.read_text().splitlines()))
    ordered = sorted(pool, key=lambda row: sha256(f"{NAME}|{row['id']}".encode()).digest())[:QUESTIONS]
    assert len(ordered) == len({row["id"] for row in ordered}) == QUESTIONS
    roster_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered)
    groups = []
    for name in sorted({row["representation"] for row in ordered}):
        rows = [row for row in ordered if row["representation"] == name]
        groups.extend((name, rows[start:start+BATCH]) for start in range(0, len(rows), BATCH))
    previous = root / "mmlupro-prompt-batch-independent-fresh"
    registration = previous / "REGISTRATION.json"
    frozen = read(registration)
    assert all(portable_voc.hash_file(previous / filename) == digest for filename, digest in frozen["artifacts"].items())
    weights = read(previous / frozen["candidate"]["weights"])
    config = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    assert config["original"] == frozen["original"]
    binding = dict(roster_sha256=sha256(roster_text.encode()).hexdigest(),
                   source_registration=portable_voc.hash_file(holdout_registration),
                   fallback_registration=portable_voc.hash_file(registration), seeds=list(SEEDS), arms=list(ARMS),
                   inputs={str(path): portable_voc.hash_file(path) for path in
                           (Path(__file__), Path(schedule_collect.__code__.co_filename),
                            Path(propose.__code__.co_filename), Path(model_collect.__code__.co_filename), REG)},
                   scope="Development comparison on a fixed hash sample from the existing CPU action holdout. "
                         "The CPU parser was already assessed on these questions. Both arms now run physically, "
                         "with no model calls for questions the schedule action resolves.")
    folder = root / NAME
    receipts = folder / "batches"
    receipts.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(binding=binding, receipts={}, started=utc())
        assert prior["binding"] == binding
        hashes = dict(prior["receipts"])
        if prior.get("status") == "complete":
            assert all(portable_voc.hash_file(receipts / name) == digest for name, digest in hashes.items())
            return
        roster = folder / "cohort.jsonl"
        if roster.exists():
            assert roster.read_text() == roster_text
        else:
            roster.write_text(roster_text)
        state = dict(binding=binding, receipts=hashes, status="running", states=0, errors=0,
                     target=QUESTIONS*len(SEEDS), started=prior["started"], updated=utc())
        atomic(manifest, state)
        try:
            backend, q, _ = v60.gate.backend_for(REG, config)
            problems, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
            bank = {p.id:p for p in problems}
            assert set(bank) == {row["id"] for row in ordered} and q.sha256 == portable_voc.Q_SHA
            scorer = load_score_module(previous / frozen["scorer"])
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm, 24, 103329+i, True) for i in range(BATCH)])

            def fallback(pairs, subjects):
                return model_collect(backend, q, v60, config, scorer, pairs, subjects, weights, 0)

            totals = defaultdict(lambda: defaultdict(Counter))
            paired = defaultdict(Counter)
            for i, (stratum, batch) in enumerate(groups):
                ids = [row["id"] for row in batch]
                subjects = [{key:row[key] for key in ("question","category")} for row in batch]
                for j, seed in enumerate(SEEDS):
                    order = list(reversed(ARMS)) if (i+j)%2 else list(ARMS)
                    expected = dict(ids=ids, seed=seed, stratum=stratum, order=order, registration=binding)
                    name = f"{i:03d}-{seed}.json"
                    path = receipts / name
                    if path.exists():
                        saved = checked_receipt(path, hashes[name]) if name in hashes else read(path)
                        assert all(saved[k] == value for k, value in expected.items())
                    else:
                        assert name not in hashes
                        pairs = [(bank[key],seed) for key in ids]
                        dispatch = {"original70": lambda: baseline(backend, q, v60, pairs),
                                    "hybrid": lambda: schedule_collect(pairs, subjects, fallback)}
                        saved = dict(**expected, arms={arm:dispatch[arm]() for arm in order})
                    assert list(saved["arms"]) == order
                    old, new = (saved["arms"][name] for name in ARMS)
                    old_hits, old_cost, _, _ = check_arm(old, ids, seed, "original70", bank, parent.regrade)
                    hits, counts = check_hybrid(new, ids, seed, bank)
                    totals[seed]["original70"].update(n=len(ids), correct=sum(old_hits), **old_cost)
                    totals[seed]["hybrid"].update(**counts)
                    paired[seed].update(improved=sum(b>a for a,b in zip(old_hits,hits,strict=True)),
                                        regressed=sum(b<a for a,b in zip(old_hits,hits,strict=True)))
                    if not path.exists():
                        atomic(path, saved)
                    hashes[name] = portable_voc.hash_file(path)
                    state.update(states=state["states"]+len(ids), updated=utc())
                    atomic(manifest, state)
                    print(state["states"],state["target"],flush=True)
            assert state["states"] == state["target"] and len(hashes) == len(groups)*len(SEEDS)
            atomic(folder / "AUDIT.json", dict(binding=binding, batches=hashes, by_seed=totals, changed=paired,
                                               independent=False))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
