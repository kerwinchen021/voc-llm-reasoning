"""Estimate the value of running Original70 at a saved state using its visible text."""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from fit_native_finalization_value import PRICES, metrics, training, transfer_rows
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
import portable_voc


def attach_text(root, groups):
    source_files = {}
    for folder, file, arc in [
        *((root / name / "metal", "manifest.json", False) for name in PANELS),
        (root / "native-thinking-end-development", "AUDIT.json", True),
    ]:
        source = folder / file
        source_files[str(source.relative_to(root))] = portable_voc.hash_file(source)
        for name, digest in read(source)["receipts"].items():
            batch = checked_batch(folder / "batches" / name, digest)
            states = ([r["state"] for r in batch["rows"]] if arc else
                      [r["original_state"] for r in batch["arms"]["original70"]["rows"]])
            panel = name.rsplit("-", 2)[0] if arc else folder.parent.name
            for state in states:
                key = state["problem_id"], state["prefix_seed"]
                row = groups[panel][key]
                assert "prefix" not in row and len(state["reasoning"]) == row["short_gen"] - row["read_gen"]
                row.update(question=state["question"], prefix=state["text"])
    assert all("prefix" in row for group in groups.values() for row in group.values())
    return source_files


def predictions(train, test, mode, alpha, use_text):
    numeric = StandardScaler().fit([r[mode] for r in train])
    a = [csr_matrix(numeric.transform([r[mode] for r in train]))]
    b = [csr_matrix(numeric.transform([r[mode] for r in test]))]
    if use_text:
        for field in ("question", "prefix"):
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            a.append(4 * vectorizer.fit_transform([r[field] for r in train]))
            b.append(4 * vectorizer.transform([r[field] for r in test]))
    target = [[int(r["full_hit"]) - int(r["short_hit"]),
               (r["full_gen"] + (r["read_gen"] if mode == "paid" else 0) - r["short_gen"]) / 1024]
              for r in train]
    model = Ridge(alpha=alpha, solver="lsqr", tol=1e-7).fit(hstack(a).tocsr(), target)
    return model.predict(hstack(b).tocsr())


def rank_diagnostic(rows, estimates):
    delta = np.array([int(r["full_hit"]) - int(r["short_hit"]) for r in rows])
    changed = delta != 0
    target = delta[changed] > 0
    return dict(full_rescues=int((delta > 0).sum()), full_regressions=int((delta < 0).sum()),
                unchanged=int((~changed).sum()),
                discordant_auc=float(roc_auc_score(target, estimates[changed, 0])) if len(set(target)) == 2 else None)


def run(root, model):
    portable_voc.bridge()
    q, *_ = inputs(root, model)
    panels = training(root, q)
    arc = transfer_rows(root, q)
    groups = dict(zip(PANELS, panels, strict=True), **arc)
    keyed = {p: {(r["id"], r["seed"]): r for r in rows} for p, rows in groups.items()}
    assert all(len(keyed[p]) == len(rows) for p, rows in groups.items())
    files = attach_text(root, keyed)
    trials = []
    for text in (False, True):
        for mode in ("pre", "paid"):
            for alpha in (2., 30., 150.):
                cross = [predictions(panels[1-i], panels[i], mode, alpha, text) for i in (0, 1)]
                for price in (None, *PRICES):
                    by_panel = [metrics(rows, pred, price, mode) for rows, pred in zip(panels, cross, strict=True)]
                    stats = [s for group in by_panel for s in group.values()]
                    if all(2 * s["gen"] <= s["control_gen"] for s in stats):
                        rank = [min(s["correct"] - s["control_correct"] for s in stats),
                                sum(s["correct"] for s in stats), -sum(s["total"] for s in stats)]
                        trials.append(dict(text=text, mode=mode, alpha=alpha, price=price,
                                           rank=rank, mmlu_held=by_panel))
    chosen = {}
    # Select before reading any ARC outcomes for scoring. Include the best text candidate
    # separately so a tie with a fixed short policy cannot mask its ranking performance.
    for label, pool in (("selected", trials), ("text_only", [t for t in trials if t["text"] and t["price"] is not None])):
        winner = max(pool, key=lambda t: t["rank"])
        args = winner["mode"], winner["alpha"], winner["text"]
        alltrain = panels[0] + panels[1]
        result = {}
        for panel, rows in arc.items():
            pred = predictions(alltrain, rows, *args)
            result[panel] = dict(by_seed=metrics(rows, pred, winner["price"], winner["mode"]),
                                 ranking=rank_diagnostic(rows, pred))
        chosen[label] = dict(winner=winner, transfer=result,
                             mmlu_ranking=[rank_diagnostic(rows, predictions(panels[1-i], rows, *args))
                                           for i, rows in enumerate(panels)])
    for path in [root / PANELS[1] / "metal/FIRST_STATE_READOUT.json",
                 *(root / name / "AUDIT.json" for name in ("arc-original-action-at-gate", "arc-short-vote-development"))]:
        files[str(path.relative_to(root))] = portable_voc.hash_file(path)
    out = root / "arc-original-action-at-gate/PREFIX_TEXT_VALUE.json"
    atomic(out, dict(independent=False, training_questions=192, transfer_questions=30, chosen=chosen,
                     feasible=trials, source_sha256=files, q_sha256=q.sha256,
                     runner_sha256=portable_voc.hash_file(Path(__file__)),
                     scope="Both seeds stay together in each MMLU panel. Compare models using opposite-panel predictions with every seed's 50% budget. Refit on both panels before ARC train-split replay. Text sees the displayed question and sampled prefix before action. Paid features charge readout on both branches. AUC is conditional on correctness discordance, descriptive with paired seeds. No end-to-end timing or independent validation."))
    for label, item in chosen.items():
        print(label, {k:v for k,v in item["winner"].items() if k != "mmlu_held"}, item["transfer"])


if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
