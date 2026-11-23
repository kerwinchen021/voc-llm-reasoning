"""Fit the residual retry rule with a cached frozen-reasoner question kernel."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from mmlupro_budget_frontier_live import NAME as SWEEP
from mmlupro_cap512_continuation import NAME as CONTINUATION
from mmlupro_cap512_joint_routing import load_panel
from mmlupro_cap512_residual_routing import RESTART, evaluate
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-semantic-routing-development"
PENALTIES = (.05, .5, 5.)


def representations(root, keys, sources):
    path = root/"mmlupro-latent-router-development"
    source = path/"AUDIT.json"
    archive = path/"embeddings.npz"
    prior = read(source)
    assert prior["registered_model"] == portable_voc.MODEL_SHA
    assert prior["registration"] == portable_voc.hash_file(REG)
    assert prior["control_sha256"] == sources["mmlupro-477-route-confirmation/AUDIT.json"]
    sweep = root/SWEEP
    audit = read(sweep/"AUDIT.json")
    assert audit["registration"]["source"] == prior["source_sha256"]
    assert portable_voc.hash_file(archive) == prior["embeddings_sha256"]
    cohort = list(map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines()))
    index = {row["id"]:i for i,row in enumerate(cohort)}
    assert len(index) == len(cohort) == 477
    order = [index[q] for q, _ in keys]
    kernel = 0.
    with np.load(archive,allow_pickle=False) as vectors:
        for name in ("endpoint", "mean"):
            raw = vectors[name].astype(np.float64)
            assert raw.shape[0] == 477 and np.isfinite(raw).all()
            norm = np.linalg.norm(raw, axis=1)
            assert np.all(norm > 0)
            unit = raw[order] / norm[order, None]
            kernel = kernel + .5 * (unit @ unit.T)
    prompts, lengths = {}, {}
    for batch, digest in audit["batches"].items():
        f = sweep/"batches"/batch
        assert portable_voc.hash_file(f) == digest
        block = read(f)
        for qid,row in zip(block["ids"],block["arms"]["512"]["rows"],strict=True):
            prompt = row["state"]["prompt"]
            assert row["state"]["question"] == cohort[index[qid]]["question"]
            assert prompts.setdefault(qid,prompt) == prompt
            lengths[qid,block["seed"]] = len(prompt)
    assert sum(map(len,prompts.values())) == prior["representation_tokens"]
    assert set(lengths) == set(keys)
    return source, prior, kernel, np.asarray([lengths[key] for key in keys])


def kernel_predictor(kernel, hybrid):
    def fit(x, train, test, labels, penalty):
        gram = kernel[np.ix_(train,train)]
        cross = kernel[np.ix_(test,train)]
        if hybrid:
            scale = x[train].std(axis=0)
            # Ignore constant columns instead of dividing unseen categories by a tiny scale.
            keep = scale > 1e-7
            seen = x[train][:,keep] / scale[keep]
            held = x[test][:,keep] / scale[keep]
            bandwidth = max(1, 2*int(keep.sum()))
            gram = .5 * (gram + np.exp(-cdist(seen,seen,"sqeuclidean")/bandwidth))
            cross = .5 * (cross + np.exp(-cdist(held,seen,"sqeuclidean")/bandwidth))
        mean = labels.mean(axis=0)
        weights = solve(gram + penalty*np.eye(len(train)),labels-mean,assume_a="pos")
        return cross @ weights + mean
    return fit


def run(root):
    clock = perf_counter()
    sources, batches, arrays, keys = load_panel(root)
    path, prior, kernel, lengths = representations(root, keys, sources)
    design, _, ledger, available, *_ = arrays
    extra = np.where(available[:,list(RESTART)].any(axis=1),lengths,0)
    paid = ledger.copy()
    paid[:, :, 2] += extra[:, None]
    continuation = read(root/CONTINUATION/"AUDIT.json")["result"]["nested"]["raw_capped_draft"]
    results = {}
    for label, blend in (("semantic", False), ("semantic_and_draft", True)):
        results[label] = evaluate(*arrays,continuation,restart_panel=(design,paid,available),
            restart_predictor=kernel_predictor(kernel,blend),restart_penalties=PENALTIES)
    sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    report = dict(states=len(keys), batches=batches, sources=sources, seconds=perf_counter()-clock,
        runner_sha256=portable_voc.hash_file(Path(__file__)), embeddings_sha256=prior["embeddings_sha256"],
        original_representation_seconds=prior["representation_seconds"],
        added_submitted_tokens={int(s):int(extra[arrays[-1]==s].sum()) for s in np.unique(arrays[-1])},
        results=results, scope="Exposed development only. Match cached prefill embeddings against the registered "
        "question order and identical cap-512 prompt lengths in both seeds. The stand-alone embedding forward pass "
        "is charged for every state with an available independent retry and emits no tokens. Cap choices remain "
        "fixed while retry risk and price are re-fit. All outcome fits are confined to training batches, both seeds "
        "held out together. No measured adaptive latency or independent holdout inference.")
    target = root/NAME
    target.mkdir(exist_ok=True)
    tmp = target/"AUDIT.next"
    tmp.write_text(json.dumps(report,indent=2)+"\n")
    tmp.replace(target/"AUDIT.json")
    print(json.dumps({k:v["residual_correction"] for k,v in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
