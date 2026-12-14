"""Fit residual conditional logit on archived, truncated numeric-choice development runs."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from tokenizers import Tokenizer

from mmlupro_blind_option_fusion import outcome
from mmlupro_blind_option_vectors import atomic
from mmlupro_option_rank_transfer import source_cases, target_cases
from mmlupro_rank_across_legacy_panels import legacy_cases
import portable_voc


NAME = "mmlu-author-dev-conditional-option-rank"


def features(row, view):
    matrix = row["features"][view]
    return matrix - matrix.mean(axis=0)


def fit(rows, view, strength):
    # Each distinct truncated question has unit total weight across its observed seeds.
    multiplicity = Counter(row["id"] for row in rows)
    weight = np.array([1 / multiplicity[row["id"]] for row in rows])
    matrices = [features(row, view) for row in rows]
    scales = np.maximum(.1, np.sqrt(np.average(
        [np.mean(matrix**2, axis=0) for matrix in matrices], axis=0, weights=weight)))
    width = max(map(len, matrices))
    x = np.zeros((len(rows), width, len(scales)))
    raw = np.full((len(rows), width), -np.inf)
    targets = np.array([row["target"] for row in rows])
    keys = np.arange(len(rows))
    for i, (row, matrix) in enumerate(zip(rows, matrices, strict=True)):
        x[i, :len(matrix)] = (matrix / scales).clip(-8., 8.)
        raw[i, :len(matrix)] = row["score"]

    def objective(coef):
        logits = raw + x @ coef
        log_norm = logsumexp(logits, axis=1)
        prob = np.exp(logits - log_norm[:, None])
        loss = weight @ (log_norm - logits[keys, targets]) + .5 * strength * (coef @ coef)
        prob[keys, targets] -= 1
        grad = np.einsum("i,ij,ijk->k", weight, prob, x) + strength * coef
        return loss, grad

    output = minimize(objective, np.zeros(len(scales)), method="L-BFGS-B", jac=True,
                      options={"ftol":1e-13, "gtol":1e-7, "maxiter":500})
    if not output.success or np.abs(output.jac).max() > .001:
        raise ValueError(f"Conditional logit failed to converge: {output.message}, {output.jac}")
    return dict(coef=output.x.tolist(), scale=scales.tolist(),
                n=len(rows), questions=len(multiplicity), max_abs_gradient=float(np.abs(output.jac).max()))


def assess(rows, reference, models, view):
    picks = []
    for row in rows:
        design = features(row, view)
        scores = [row["score"] + (design / model["scale"]).clip(-8., 8.) @ model["coef"] for model in models]
        picks.append((int(np.argmax(np.mean(scores, axis=0))), 0, 0, "first"))
    return outcome(rows, reference, picks)


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    panels = dict(p477=source_cases(root, tokenizer), p485=legacy_cases(root, tokenizer))
    target, baseline, bindings = target_cases(root, tokenizer)
    sets = [{r["id"] for r in data} for data in (panels["p477"][0],panels["p485"][0],target)]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(len(sets)) for j in range(i))
    for rows, _, files in panels.values():
        assert len(set((row["id"],row["seed"]) for row in rows)) == len(rows)
        bindings.update(files)
    trials = []
    for view in ("number_shape","combined"):
        for strength in (1.,10.,100.):
            models = {key:fit(rows,view,strength) for key,(rows,_,_) in panels.items()}
            held = {}
            for key, other in (("p477","p485"),("p485","p477")):
                rows, ref, _ = panels[key]
                held[key] = assess(rows,ref,[models[other]],view)
            per_seed = [s for panel in held.values() for s in panel.values()]
            trials.append(dict(view=view,penalty=strength,models=models,held=held,
                               min_gain=min(s["delta_pp"] for s in per_seed),
                               min_saving=min(s["generated_saving_pct"] for s in per_seed)))
    eligible = [trial for trial in trials if trial["min_saving"] >= 50.]
    winner = max(eligible,key=lambda t:(t["min_gain"],t["min_saving"],t["penalty"])) if eligible else None
    transfer = None if winner is None else assess(target,baseline,list(winner["models"].values()),winner["view"])
    directory = root/NAME
    directory.mkdir(exist_ok=True)
    atomic(directory/"AUDIT.json",dict(independent=False,new_generations=0,
        runner_sha256=portable_voc.hash_file(Path(__file__)),source_sha256=bindings,
        accounting="Measured native432 plus all tokens of a changed answer. Original70 and native432 include all rows, including those with no truncation. No new measured wall time.",
        selection="Maximum worst cross-source seed accuracy delta among configurations saving >=50% generated in each source and seed, then worst saving, then larger penalty. Exposed MMLU 96 only scored after selection.",
        candidates=trials,selected=None if winner is None else dict(view=winner["view"],penalty=winner["penalty"]),
        exposed_mmlu96=transfer))
    if winner:
        for name, metrics in list(winner["held"].items())+[("MMLU96",transfer)]:
            print(name,[(seed,s["correct"],s["original_correct"],round(s["delta_pp"],2),round(s["generated_saving_pct"],2),round(s["total_saving_pct"],2)) for seed,s in metrics.items()])
        print("Selected",winner["view"],winner["penalty"])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
