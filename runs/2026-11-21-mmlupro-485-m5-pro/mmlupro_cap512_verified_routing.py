"""Cross-fit routing with every requested validity probe and retry charged."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_cap512_absolute_verifier import ALTERNATIVES, NAME as VERIFIER
from mmlupro_cap512_continuation import NAME as CONTINUATION
from mmlupro_cap512_joint_routing import load_panel
from mmlupro_cap512_residual_routing import ACTIONS, RESTART, evaluate
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-verified-routing-development"


def panel(design, ledger, available, keys, probes, mode):
    values = np.zeros((len(keys), 2))
    costs = ledger.copy()
    legal = available.copy()
    armed = [ACTIONS.index(name) for name in ALTERNATIVES]
    if mode != "trigger_only":
        legal[:, [action for action in RESTART if action not in armed]] = False
    for i, key in enumerate(keys):
        item = probes[key]
        if item is None:
            legal[i, list(RESTART)] = False
            continue
        if mode == "restricted_control":
            continue
        choices = item["choices"]
        original = choices["fixed_512"]
        first = item["verdicts"][original]
        values[i] = (1., first["logit_delta"])
        costs[i, :, 1:] += (first["generated"], first["submitted"])
        if mode == "trigger_only":
            continue
        for action in armed:
            name = ACTIONS[action]
            assert legal[i, action] == (name in choices)
            if not legal[i, action] or choices[name] == original:
                continue
            result = item["verdicts"][choices[name]]
            costs[i, action, 1:] += (result["generated"],result["submitted"])
            if result["logit_delta"] <= first["logit_delta"] or (
                    mode == "positive_comparison" and result["logit_delta"] <= 0):
                # Rejection changes only the answer, not the expense already incurred.
                costs[i, action, 0] = ledger[i, 0, 0]
    augmented = design if mode == "restricted_control" else np.c_[design, values]
    return augmented, costs, legal


def run(root):
    clock = perf_counter()
    sources, batches, arrays, keys = load_panel(root)
    design, _, ledger, available, *_ = arrays
    continuation_path = root/CONTINUATION/"AUDIT.json"
    continuation = read(continuation_path)["result"]["nested"]["raw_capped_draft"]
    folder = root/VERIFIER
    manifest = read(folder/"manifest.json")
    verdict_path = folder/"AUDIT.json"
    verdicts = read(verdict_path)
    assert manifest["status"] == "complete" and manifest["states"] == len(keys) == verdicts["states"] == 954
    assert manifest["registration"] == verdicts["registration"] and manifest["errors"] == 0
    assert len(verdicts["batches"]) == batches
    assert all(sources[path] == check for path, check in verdicts["registration"]["sources"].items())
    observed = {}
    for name, digest in sorted(verdicts["batches"].items()):
        file = folder/"batches"/name
        assert portable_voc.hash_file(file) == digest
        batch = read(file)
        for qid, item in zip(batch["ids"],batch["rows"],strict=True):
            key = (qid,batch["seed"])
            assert key not in observed
            observed[key] = item
    assert set(observed) == set(keys)
    results = {}
    for mode in ("restricted_control", "trigger_only", "relative_comparison", "positive_comparison"):
        restart_panel = panel(design, ledger, available, keys, observed, mode)
        results[mode] = evaluate(*arrays, continuation, restart_panel=restart_panel)
    destination = root/NAME
    destination.mkdir(exist_ok=True)
    sources[str(verdict_path.relative_to(root))] = portable_voc.hash_file(verdict_path)
    tmp = destination/"AUDIT.next"
    tmp.write_text(json.dumps(dict(states=len(keys), batches=batches, sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)), seconds=perf_counter()-clock,
        results=results, scope="Both seeds held out together by batch group. The capped continuation rule is "
        "fixed. A paid incumbent yes/no score may inform uncapped retry selection. Comparisons also pay the "
        "alternative score when the retry disagrees, and rejection keeps the prior answer. The restricted "
        "control uses the same two actions without new verdict features or their input and output costs. "
        "Score requests cost one output token each; the complete retry and readout keep their measured ledger. "
        "The combined policy is a replay, with no independent validation or adaptive timing."),indent=2)+"\n")
    tmp.replace(destination/"AUDIT.json")
    print(json.dumps({k:v["residual_correction"] for k,v in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
