"""Measure cheaper replacements for the frozen MMLU development probe's native path."""

from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_prompt_native_live import blind, near
from mmlupro_route_confirmation import BATCH, REG
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    root = root.resolve()
    parent_dir = root / "mmlu-author-dev-paired-probe"
    dev = read(parent_dir / "AUDIT.json")
    parent_state = read(parent_dir / "manifest.json")
    assert parent_state["status"] == "complete" and parent_state["receipts"] == dev["batches"]
    cohort = parent_dir / "cohort.jsonl"
    assert portable_voc.hash_file(cohort) == dev["cohort_sha256"]
    bank, _ = load_problems(DataConfig(
        source="jsonl", split="train", partition="all", limit=None, path=str(cohort)))
    problems = {p.id: p for p in bank}
    assert set(problems) == set(dev["binding"]["ids"])
    config = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    official = root / "mmlupro-prompt-batch-independent-fresh"
    reg = read(official / "REGISTRATION.json")
    assert dev["binding"]["frozen_run"] == portable_voc.hash_file(official / "REGISTRATION.json")
    scorer_path = official / reg["scorer"]
    assert portable_voc.hash_file(scorer_path) == reg["artifacts"][reg["scorer"]]
    scorer = load_score_module(scorer_path)
    jobs = []
    for name, digest in sorted(dev["batches"].items()):
        path = parent_dir / "batches" / name
        assert portable_voc.hash_file(path) == digest
        receipt = read(path)
        assert receipt["registration"] == dev["binding"]
        reference = receipt["arms"]["candidate"]
        subset = [row for row in reference["rows"] if row["entry_action"] == "native_512"]
        if subset:
            jobs.append((name, digest, receipt["seed"], subset, reference["policy_paths"]["native_512"]))

    folder = root / "mmlu-author-dev-native-replacements"
    receipts = folder / "batches"
    receipts.mkdir(parents=True, exist_ok=True)
    status = folder / "manifest.json"
    binding = dict(parent=portable_voc.hash_file(parent_dir / "AUDIT.json"),
                   runner=portable_voc.hash_file(Path(__file__)), actions=["blind_112", "readout_432"])
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(status) if status.exists() else dict(binding=binding, receipts={}, started=utc())
        assert prior["binding"] == binding
        hashes = dict(prior["receipts"])
        if prior.get("status") == "complete":
            assert all(portable_voc.hash_file(receipts / name) == digest for name, digest in hashes.items())
            return
        state = dict(binding=binding, status="running", states=0, target=sum(len(j[3]) for j in jobs),
                     errors=0, receipts=hashes, started=prior["started"], updated=utc())
        atomic(status, state)
        try:
            backend, q, _ = v60.gate.backend_for(REG, config)
            assert q.sha256 == portable_voc.Q_SHA
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm, 24, 103329 + i, True) for i in range(BATCH)])
            totals = defaultdict(lambda: defaultdict(Counter))
            for name, digest, seed, rows, measured in jobs:
                ids = [row["id"] for row in rows]
                reference = [row["correct"] for row in rows]
                expected = dict(source=digest, seed=seed, ids=ids)
                pairs = [(problems[key], seed) for key in ids]
                destination = receipts / name
                if name in hashes:
                    assert portable_voc.hash_file(destination) == hashes[name]
                if destination.exists():
                    result = read(destination)
                    assert all(result[k] == v for k, v in expected.items())
                else:
                    result = dict(**expected, arms={
                        "blind_112": blind(backend, v60, scorer, pairs, 112),
                        "readout_432": near(backend, q, v60, config, scorer, pairs, 432),
                    })
                    atomic(destination, result)
                assert result["arms"].keys() == set(binding["actions"])
                totals[seed]["native_512"].update(n=len(ids), correct=sum(reference), **measured)
                for arm, body in result["arms"].items():
                    hits, cost, _, _ = check_arm(body, ids, seed, arm, problems, parent.regrade)
                    totals[seed][arm].update(n=len(ids), correct=sum(hits), **cost,
                        improved=sum(b > a for a, b in zip(reference, hits, strict=True)),
                        regressed=sum(b < a for a, b in zip(reference, hits, strict=True)))
                hashes[name] = portable_voc.hash_file(destination)
                state.update(states=state["states"] + len(ids), updated=utc())
                atomic(status, state)
                print(state["states"], state["target"], flush=True)
            assert state["states"] == state["target"] and len(hashes) == len(jobs)
            atomic(folder / "AUDIT.json", dict(binding=binding, batches=hashes, by_seed=totals,
                scope="Development-only physical action probes on questions sent to native_512 by the frozen policy. "
                      "Seconds measure isolated subpaths. Whole-policy timing requires a new live batch run."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", errors=1, detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(status, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
