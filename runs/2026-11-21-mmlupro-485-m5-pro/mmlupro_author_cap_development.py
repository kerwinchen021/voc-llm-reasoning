"""Paired live evaluation of the frozen route and a cheaper native branch on development questions."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_prompt_batch_mmlu_development import NAME as PILOT
from mmlupro_prompt_native_live import OPTIONS, blind, choose_entry, collect, near
from mmlupro_route_confirmation import BATCH, REG, SEEDS
from mmlupro_v60_submitted_audit import read
from stage_mmlu_author_development import NAME as BANK
import portable_voc
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems


NAME = "mmlu-author-dev-cap432-live"
ARMS = ("original70", "frozen", "native432")
QUESTIONS = 96
SUBSTITUTE_CAP = 432


def collect_shorter(backend, q, v60, config, scorer, pairs, subjects, weights):
    start = perf_counter()
    entry = weights["folds"]["0"]["entry"]
    assigned = choose_entry(subjects, weights["entry_categories"], entry)
    records = [None] * len(pairs)
    costs = {}
    for action in OPTIONS:
        indices = [i for i, route in enumerate(assigned) if route == action]
        if not indices:
            continue
        batch = [pairs[i] for i in indices]
        path = "native_replacement_432" if action == "native_512" else action
        cap = SUBSTITUTE_CAP if action == "native_512" else int(action.rsplit("_", 1)[1])
        if action.startswith("blind_"):
            run = blind(backend, v60, scorer, batch, cap)
        else:
            run = near(backend, q, v60, config, scorer, batch, cap)
        for i, row in zip(indices, run["rows"], strict=True):
            assert (row["id"], row["seed"]) == (pairs[i][0].id, pairs[i][1])
            records[i] = dict(row, entry_action=action, executed_path=path)
        costs[path] = {key: run[key] for key in ("generated", "submitted", "decode_requests", "seconds")}
    assert all(row is not None for row in records)
    sums = {key: sum(path[key] for path in costs.values()) for key in ("generated", "submitted", "decode_requests")}
    return dict(**sums, rows=records, policy_paths=costs, seconds=perf_counter() - start)


def select(root):
    audit_file = root / BANK / "EXPOSURE_AUDIT.json"
    audit = read(audit_file)
    source = audit_file.parent / audit["cohort"]
    assert audit["role"] == "development_only" and audit["model_run"] is False
    assert portable_voc.hash_file(source) == audit["cohort_sha256"]
    pilot_file = root / PILOT / "AUDIT.json"
    pilot = read(pilot_file)
    assert pilot["binding"]["source_cohort_sha256"] == audit["cohort_sha256"]
    excluded = set(pilot["binding"]["ids"])
    eligible = [row for row in map(json.loads, source.read_text().splitlines())
                if row["source_split"] in {"dev", "validation"} and row["id"] not in excluded]
    selected = sorted(eligible, key=lambda row: sha256(f"{NAME}|{row['id']}".encode()).digest())[:QUESTIONS]
    assert len(selected) == len({row["id"] for row in selected}) == QUESTIONS
    return selected, audit_file, source, pilot_file


def audit_arms(results, expected, indexed, regrade, metrics, changes):
    assert set(results) == set(ARMS)
    hits = {}
    for arm, body in results.items():
        outcomes, cost, _, _ = check_arm(body, expected["ids"], expected["seed"], arm, indexed, regrade)
        metrics[arm].update(n=len(outcomes), correct=sum(outcomes), **cost)
        hits[arm] = outcomes
    first = [row["entry_action"] for row in results["frozen"]["rows"]]
    second = [row["entry_action"] for row in results["native432"]["rows"]]
    assert first == second
    for arm in ("frozen", "native432"):
        for old, new in zip(hits["original70"], hits[arm], strict=True):
            changes[arm].update(improved=int(new > old), regressed=int(new < old))
    for route, old, new in zip(first, hits["frozen"], hits["native432"], strict=True):
        changes[f"native432_vs_frozen/{route}"].update(
            n=1, improved=int(new > old), regressed=int(new < old))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    root = root.resolve()
    selected, audit_file, source, pilot_file = select(root)
    independent = root / "mmlupro-prompt-batch-independent-fresh"
    previous = read(independent / "manifest.json")
    registration = independent / "REGISTRATION.json"
    frozen = read(registration)
    assert previous["status"] == "complete" and previous["registration"] == portable_voc.hash_file(registration)
    assert all(portable_voc.hash_file(independent / filename) == value
               for filename, value in frozen["artifacts"].items())
    assert portable_voc.hash_file(Path(collect.__code__.co_filename)) == frozen["artifacts"][frozen["candidate"]["runtime"]]
    weights = read(independent / frozen["candidate"]["weights"])
    config = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    assert config["original"] == frozen["original"]
    roster_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode()
    binding = dict(arms=list(ARMS), seeds=list(SEEDS), cap=SUBSTITUTE_CAP, batch_size=BATCH,
        previous_registration=previous["registration"], roster_sha256=sha256(roster_bytes).hexdigest(),
        inputs={str(path): portable_voc.hash_file(path) for path in
                (Path(__file__), audit_file, source, pilot_file, REG, Path(check_arm.__code__.co_filename))},
        scope="Development only. Select 96 non-pilot author dev/validation prompts by a fixed hash. "
              "Hold entry choices constant and physically replace only native_512. All three arms are measured.")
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
            assert read(folder / "AUDIT.json")["batches"] == hashes
            return
        roster = folder / "cohort.jsonl"
        if roster.exists():
            assert roster.read_bytes() == roster_bytes
        else:
            roster.write_bytes(roster_bytes)
        status = dict(binding=binding, receipts=hashes, status="running", states=0, errors=0,
                      target=len(selected) * len(SEEDS), started=prior["started"], updated=utc())
        atomic(manifest, status)
        try:
            backend, q, _ = v60.gate.backend_for(REG, config)
            bank, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
            indexed = {p.id: p for p in bank}
            assert set(indexed) == {row["id"] for row in selected} and q.sha256 == portable_voc.Q_SHA
            scorer = load_score_module(independent / frozen["scorer"])
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm, 24, 103329 + i, True) for i in range(BATCH)])
            metrics = defaultdict(lambda: defaultdict(Counter))
            changes = defaultdict(lambda: defaultdict(Counter))
            for offset in range(0, len(selected), BATCH):
                batch = selected[offset:offset + BATCH]
                group = offset // BATCH
                ids = [row["id"] for row in batch]
                subjects = [{field: row[field] for field in ("question", "category")} for row in batch]
                rotation = group % len(ARMS)
                for i, seed in enumerate(SEEDS):
                    order = list(ARMS[rotation:] + ARMS[:rotation])
                    if i % 2:
                        order.reverse()
                    expected = dict(ids=ids, seed=seed, order=order, registration=binding)
                    name = f"{group:03d}-{seed}.json"
                    path = receipts / name
                    if path.exists():
                        assert name not in hashes or portable_voc.hash_file(path) == hashes[name]
                        saved = read(path)
                        assert all(saved[k] == v for k, v in expected.items())
                    else:
                        assert name not in hashes
                        pairs = [(indexed[key], seed) for key in ids]
                        dispatch = {
                            "original70": lambda: baseline(backend, q, v60, pairs),
                            "frozen": lambda: collect(backend, q, v60, config, scorer, pairs, subjects, weights, 0),
                            "native432": lambda: collect_shorter(backend, q, v60, config, scorer, pairs, subjects, weights),
                        }
                        saved = dict(**expected, arms={arm: dispatch[arm]() for arm in order})
                    audit_arms(saved["arms"], expected, indexed, parent.regrade, metrics[seed], changes[seed])
                    if not path.exists():
                        atomic(path, saved)
                    hashes[name] = portable_voc.hash_file(path)
                    status.update(states=status["states"] + len(ids), updated=utc())
                    atomic(manifest, status)
                    print(status["states"], status["target"], flush=True)
            assert status["states"] == status["target"] and len(hashes) == len(selected) // BATCH * len(SEEDS)
            atomic(folder / "AUDIT.json", dict(binding=binding, batches=hashes, by_seed=metrics,
                                              changes_by_seed=changes, independent=False))
            status["status"] = "complete"
        except BaseException as error:
            status.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"] = utc()
            atomic(manifest, status)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
