"""Measure matched baseline and frozen-path inputs on new non-test MMLU development questions."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation import commit_pair
from mmlupro_prompt_native_live import collect
from mmlupro_route_confirmation import BATCH, REG, SEEDS
from mmlupro_v60_submitted_audit import read
from stage_mmlu_author_development import NAME as BANK
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


NAME = "mmlu-author-dev-paired-probe"
QUESTIONS = 32


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    root = root.resolve()
    source = root / BANK / "EXPOSURE_AUDIT.json"
    audit = read(source)
    cohort = source.parent / audit["cohort"]
    assert audit["role"] == "development_only" and audit["model_run"] is False
    assert portable_voc.hash_file(cohort) == audit["cohort_sha256"]
    eligible = [r for r in map(json.loads, cohort.read_text().splitlines())
                if r["source_split"] in ("dev", "validation")]
    rows = sorted(eligible, key=lambda r: sha256(f"{NAME}|{r['id']}".encode()).digest())[:QUESTIONS]
    assert len(rows) == len({r["id"] for r in rows}) == QUESTIONS
    independent = root / "mmlupro-prompt-batch-independent-fresh"
    completed = read(independent / "manifest.json")
    assert (completed["status"], completed["states"], completed["errors"]) == ("complete", 812, 0)
    registration = independent / "REGISTRATION.json"
    frozen = read(registration)
    assert completed["registration"] == portable_voc.hash_file(registration)
    assert all(portable_voc.hash_file(independent / filename) == h for filename,h in frozen["artifacts"].items())
    frozen_weights = independent / frozen["candidate"]["weights"]
    runtime = Path(collect.__code__.co_filename)
    assert portable_voc.hash_file(runtime) == frozen["artifacts"][frozen["candidate"]["runtime"]]
    weights = read(frozen_weights)
    dev_registration = portable_voc.hash_file(REG)
    development = portable_voc.verify_inputs(REG, dev_registration)
    assert development["original"] == frozen["original"]
    binding = dict(author_source_sha256=portable_voc.hash_file(source),
        source_cohort_sha256=audit["cohort_sha256"], frozen_run=completed["registration"],
        frozen_weights=portable_voc.hash_file(frozen_weights), frozen_runtime=portable_voc.hash_file(runtime),
        runner=portable_voc.hash_file(Path(__file__)), seeds=list(SEEDS), ids=[r["id"] for r in rows],
        scope="Exposed development, selected from author's dev and validation partitions by a fixed hash. "
              "Paired Original70 and the unchanged batch-budget candidate. A calibration probe only.")
    folder = root / NAME
    receipts = folder / "batches"
    receipts.mkdir(parents=True, exist_ok=True)
    status = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = read(status) if status.exists() else dict(binding=binding, started=utc(), receipts={})
        assert saved["binding"] == binding
        hashes = dict(saved["receipts"])
        if saved.get("status") == "complete":
            assert all(portable_voc.hash_file(receipts / n) == h for n,h in hashes.items())
            return
        path = folder / "cohort.jsonl"
        encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.exists():
            assert path.read_text() == encoded
        else:
            path.write_text(encoded)
        state = dict(binding=binding, started=saved["started"], receipts=hashes, status="running",
                     states=0, target=len(rows) * len(SEEDS), errors=0)
        atomic(status, state)
        try:
            backend, q, _ = v60.gate.backend_for(REG, development)
            bank, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None,path=str(path)))
            indexed = {p.id: p for p in bank}
            assert set(indexed) == set(binding["ids"]) and q.sha256 == portable_voc.Q_SHA
            scorer = load_score_module(independent / frozen["scorer"])
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm, 24, 103329 + i, True) for i in range(BATCH)])
            totals = defaultdict(lambda: defaultdict(Counter))
            for offset in range(0, len(rows), BATCH):
                selected = rows[offset:offset + BATCH]
                ids = [r["id"] for r in selected]
                subjects = [{k: r[k] for k in ("question", "category")} for r in selected]
                group = offset // BATCH
                for i, seed in enumerate(SEEDS):
                    order = ["original70", "candidate"]
                    if (i + group) % 2:
                        order.reverse()
                    expected = dict(ids=ids, seed=seed, order=order, registration=binding)
                    pairs = [(indexed[key],seed) for key in ids]

                    def perform(arm):
                        if arm == "original70":
                            return baseline(backend, q, v60, pairs)
                        return collect(backend, q, v60, development, scorer, pairs, subjects, weights, 0)

                    filename = f"{group:03d}-{seed}.json"
                    output = receipts / filename
                    hashes[filename] = commit_pair(output, expected, hashes.get(filename), perform,
                                                   indexed, parent.regrade, atomic)
                    result = read(output)["arms"]
                    for arm, body in result.items():
                        hits, measured, _, _ = check_arm(body, ids, seed, arm, indexed, parent.regrade)
                        totals[seed][arm].update(n=len(hits), correct=sum(hits), **measured)
                    state.update(states=state["states"]+len(ids), updated=utc())
                    atomic(status, state)
                    print(state["states"],state["target"], flush=True)
            assert state["states"] == state["target"] and len(hashes) == len(rows) // BATCH * len(SEEDS)
            atomic(folder / "AUDIT.json", dict(binding=binding, batches=hashes, by_seed=totals,
                cohort_sha256=portable_voc.hash_file(path), independent=False))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", detail=f"{type(error).__name__}: {error}", errors=1)
            raise
        finally:
            state["updated"] = utc()
            atomic(status,state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
