"""Test whether already paid decode effort improves the checkpoint decision."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer, early_risks
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_short_route import EARLY, fit_route
from mmlupro_mixed_training_data import load
from mmlupro_near_cap_readout import CAPS
from mmlupro_near_cap_routing import load_near
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-near-cap-observed-effort-development"


def raw_lengths(root, study, keys, batches):
    _, _, _, inputs = controls(root, study)
    lengths = {}
    for name, ids, seed, _, arm, _ in inputs:
        for qid, row in zip(ids, arm["rows"], strict=True):
            key = qid, seed
            assert key == (row["id"], row["seed"]) and key not in lengths
            draft = row["answer"] or {}
            lengths[key] = len(row["state"]["reasoning"]), len(draft.get("token_ids", ())), f"{study}/{name}"
    assert lengths.keys() == set(keys)
    mapped = [lengths[key] for key in keys]
    assert [entry[2] for entry in mapped] == batches.tolist()
    return np.asarray([entry[:2] for entry in mapped], dtype=int)


def observed_features(lengths, batches, cap):
    thought, draft = lengths.T
    partial = thought + np.minimum(draft, cap)
    final = thought + draft
    _, groups = np.unique(batches, return_inverse=True)
    sizes = np.bincount(groups)
    avg = np.bincount(groups, weights=partial) / sizes
    square = np.bincount(groups, weights=partial ** 2) / sizes
    variation = np.sqrt(np.maximum(0., square - avg ** 2))
    before = np.c_[thought, partial, avg[groups], variation[groups]]
    after = np.c_[thought, final, avg[groups], variation[groups]]
    return before, after


def run(root):
    categories, raw = load(root)
    names, initial = incorporate(root, raw)
    initial["485"] = complete_transfer(root, initial["485"])
    lengths = {study: raw_lengths(root, study, p.keys, p.batches) for study, p in initial.items()}
    prior = root / "mmlupro-near-cap-routing-development" / "AUDIT.json"
    controls_by_cap = read(prior)["results"]
    sources = {str(prior.relative_to(root)): portable_voc.hash_file(prior)}
    report, costs = {}, {}
    for cap in CAPS:
        names_at_cap = (*names[:EARLY], f"readout_{cap}", *names[EARLY + 1:])
        panels = {study: load_near(root, p, study, cap, len(categories)) for study, p in initial.items()}
        _, observed = contextualize(panels)
        augmented = {}
        costs[cap] = {}
        for study, p in observed.items():
            before, after = observed_features(lengths[study], p.batches, cap)
            assert (before[:, 1] <= p.ledger[:, EARLY, 1]).all()
            assert (after[:, 1] <= p.ledger[:, 0, 1]).all()
            augmented[study] = replace(p, early=np.c_[p.early, before], late=np.c_[p.late, after])
            sources.update(p.sources)
            costs[cap].update({int(seed): float(before[p.seeds == seed, 1].mean()) for seed in set(p.seeds)})
        report[cap] = {}
        for scope in ("477", "joint"):
            test = {study: p for study, p in augmented.items() if scope == "joint" or study == scope}
            outcome = fit_route(test, 512, names_at_cap, late_predictor=continuation_risks, early_predictor=early_risks)
            old = controls_by_cap[str(cap)]["conditional"][scope]
            assert json.loads(json.dumps(outcome["fixed_readout_384"])) == old["fixed_early_readout"]
            outcome["fixed_early_readout"] = outcome.pop("fixed_readout_384")
            report[cap][scope] = dict(control=old, observed_effort=outcome)
            print(cap, scope, {s: (x["correct"], round(x["generated_saving_pct"], 3),
                round(x["total_saving_pct"], 3), x["passes"]) for s, x in outcome["by_seed"].items()}, flush=True)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    partial = folder / "AUDIT.next"
    partial.write_text(json.dumps(dict(results=report, paid_native_tokens_per_question=costs, sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Exposed development. Add native reasoning length, the actual spent decode tokens, and "
              "the mean and spread of those tokens in the physical batch at the first checkpoint. "
              "The 512 decision may see the current row's additional spend; its batch columns keep "
              "their first-checkpoint values so peers' later draws are never required. No Original70 "
              "cost is a feature. Keep existing nested risk fits and all paired token receipts."),
        indent=2) + "\n")
    partial.replace(folder / "AUDIT.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
