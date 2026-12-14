"""Measure four trace-conditioned reads only on source disagreements, using frozen early traces."""
import fcntl
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

import portable_voc
from fit_science_trace_readout import examples, folds, select, stats, train_weights
from fuse_short_entry_answers import aligned
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_rotated_short_options import read_choices


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    src = root / "short-option-rotation-development/mmlu-transfer/science-training/sciq"
    audit_path = src / "paired/AUDIT.json"
    pilot = read(src / "pilot/REGISTRATION.json")
    _, plan, _, _, binding = inputs(root, portable_voc.MODEL.parent)
    assert binding["files"] == pilot["model"]
    out = src / "disputed-trace"
    out.mkdir(exist_ok=True)
    registration = out / "REGISTRATION.json"
    spec = dict(training=hash_file(audit_path), runner=hash_file(Path(__file__)),
                readout=hash_file(Path(read_choices.__code__.co_filename)), model=pilot["model"],
                rule="Only when the native numeric and mean entry-letter ranks disagree, run four paid letter readouts conditioned on the entire early reasoning trace. Each resubmission and generated letter is billed. Fit choice weights on SciQ question-grouped folds. Consider later transfer only if both source seeds improve.")
    if registration.exists():
        assert read(registration) == spec
    else:
        atomic(registration, spec)
    vocab = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    train, _ = examples(root)
    by_id = {(r["id"], r["seed"]): r for r in train}
    hashes = {}
    wall = {}
    backend = None
    for name, digest in read(audit_path)["receipts"].items():
        raw = checked_batch(src / name, digest)
        early = raw["arms"]["early"]["rows"]
        dest = out / Path(name).name
        if not dest.exists():
            if backend is None:
                backend, _, _ = v60.gate.backend_for(REG, plan)
            start = perf_counter()
            draws = {}
            for k, e in early.items():
                native = e["native"]
                if native["readout"]["choice"] == int(aligned(e["entry"]).argmax()):
                    continue
                state = native["state"]
                notes = vocab.decode(state["reasoning"], skip_special_tokens=True)
                draws[k] = read_choices(backend, state["question"], [notes])
            atomic(dest, dict(registration=hash_file(registration), source=digest, draws=draws, seconds=perf_counter()-start))
        got = read(dest)
        assert got["source"] == digest and got["registration"] == hash_file(registration)
        hashes[dest.name] = hash_file(dest)
        seed = int(dest.stem.split("-")[-1])
        wall[seed] = wall.get(seed, 0.) + got["seconds"]
        for k, e in early.items():
            r = by_id[k, seed]
            eligible = e["native"]["readout"]["choice"] != int(aligned(e["entry"]).argmax())
            assert eligible == (k in got["draws"])
            r["eligible"] = eligible
            if eligible:
                draws = got["draws"][k]
                assert len(draws) == 4 and all(d["generated"] == 1 for d in draws)
                r["x"] = np.column_stack([r["x"][:, :3], aligned(draws)])
                r["gen"] += 4
                r["total"] += sum(d["submitted"] + d["generated"] for d in draws)
    fold = folds(train, 5)
    choices = [r["base"] for r in train]
    for j in range(5):
        fit = [r for r in train if r["eligible"] and fold[r["id"]] != j]
        ix = [i for i, r in enumerate(train) if r["eligible"] and fold[r["id"]] == j]
        answers = select([train[i] for i in ix], train_weights(fit, 4))
        for i, answer in zip(ix, answers, strict=True):
            choices[i] = answer
    result = stats(train, choices)
    for seed, s in result.items():
        s.update(reviewed=sum(r["eligible"] for r in train if r["seed"] == seed), component_seconds=wall[seed])
    passed = all(s["correct"] > s["early"] for s in result.values())
    atomic(out / "AUDIT.json", dict(registration=hash_file(registration), receipts=hashes, independent=False,
        source_only=True, grouped_folds=fold, by_seed=result, eligible_for_transfer=passed,
        whole_policy_seconds=None, scope="Physical review calls, source cross-validated decisions. Numeric early plus separate review token bills; component time only. ARC labels do not enter fitting or selection."))
    print(result, "eligible for transfer", passed)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    with (root / "short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)
