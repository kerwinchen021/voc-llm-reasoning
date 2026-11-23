"""Report paired cost uncertainty and pre-generation forecast error after the independent run."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

from mmlupro_fresh_confirmation_audit import checked_receipt, read
from mmlupro_prompt_native_joint import OPTIONS, allocate
from mmlupro_prompt_native_live import features_for_batch, transform_questions
import portable_voc


METRICS = ("correct", "generated", "submitted", "total", "seconds")
ARMS = ("original70", "candidate")
BOOTSTRAP = 20_000


def projected_paths(subjects, weights):
    """Replay the registered entry forecast without generating or inspecting labels."""
    entry = weights["folds"]["0"]["entry"]
    cfg, model = entry["configuration"], entry["model"]
    mode = cfg["mode"]
    x = features_for_batch(subjects, weights["entry_categories"], mode.startswith("batch"))
    x = (x - model["center"]) / model["scale"]
    if mode.endswith("lexical"):
        shape = tuple(model["text_shape"])
        corpus = csr_matrix((model["text_values"], model["text_columns"], model["text_offsets"]), shape=shape)
        terms = transform_questions(subjects, n_features=shape[1])
        similarities = x.clip(-6., 6.) @ np.asarray(model["training_numeric"]).T / x.shape[1]
        estimates = ((terms @ corpus.T).toarray() + similarities) @ model["dual"] + model["response_mean"]
    else:
        estimates = np.c_[np.ones(len(subjects)), x] @ model["weight"]
    entry_estimates = estimates[:, :-len(OPTIONS)].reshape(len(subjects), len(OPTIONS) - 1, 3)
    gains = entry_estimates[:, :, 0] - cfg["margin"] - cfg["risk"] * entry_estimates[:, :, 2].clip(0, 1)
    cost_estimates = estimates[:, -len(OPTIONS):]
    picks = allocate(np.c_[np.zeros(len(subjects)), gains], cost_estimates,
                     np.arange(len(subjects))[None, :], cfg["allowance_per_question"])
    predicted = defaultdict(float)
    for idx, pick in enumerate(picks):
        predicted[OPTIONS[pick]] += float(max(1., cost_estimates[idx, pick]))
    return [OPTIONS[p] for p in picks], dict(predicted)


def forecast_error(predicted_actual):
    if not len(predicted_actual):
        return dict(batches=0)
    x = np.asarray(predicted_actual, dtype=float)
    assert x.ndim == 2 and x.shape[1] == 2 and (x > 0).all()
    expected, observed = x.T
    return dict(batches=len(x), forecast_generated=float(expected.sum()), actual_generated=int(observed.sum()),
                wape_pct=float(100 * np.abs(expected - observed).sum() / observed.sum()),
                relative_bias_pct=float(100 * (expected.sum() / observed.sum() - 1)))


def interval(strata):
    """Bootstrap full paired groups, sharing draws across arms and seeds."""
    rng = np.random.default_rng(103313)
    values = np.zeros((BOOTSTRAP, 2, 2, 6), dtype=float)
    for grouped in strata:
        records = np.asarray(grouped)
        assert records.ndim == 4 and records.shape[1:] == (2, 2, 6)
        counts = rng.multinomial(len(records), np.full(len(records), 1 / len(records)), size=BOOTSTRAP)
        values += np.einsum("bg,gsam->bsam", counts, records)
    baseline, candidate = values[:, :, 0], values[:, :, 1]
    assert np.array_equal(baseline[:, :, 0], candidate[:, :, 0])
    delta = 100 * (candidate[:, :, 1] - baseline[:, :, 1]) / baseline[:, :, 0]
    saved = 100 * (1 - candidate[:, :, 2:] / baseline[:, :, 2:])
    return [
        dict(accuracy_delta_pp=np.quantile(delta[:, s], [.025, .975]).tolist(),
             **{f"{name}_saving_pct": np.quantile(saved[:, s, j], [.025, .975]).tolist()
                for j, name in enumerate(METRICS[1:])})
        for s in range(2)]


def run(output):
    state = read(output / "manifest.json")
    if (state["status"], state["states"], state["errors"]) != ("complete", state["target"], 0):
        raise ValueError("Wait for the independent run to finish before reviewing results.")
    seal = portable_voc.hash_file(output / "REGISTRATION.json")
    registration = read(output / "REGISTRATION.json")
    proof_path = output / "INDEPENDENT_VERIFIED.json"
    verified = read(proof_path)
    acquire_path = output / "ACQUISITION.json"
    acquisition = read(acquire_path)
    assert verified["registration"] == acquisition["registration"] == state["registration"] == seal
    assert verified["acquisition_sha256"] == portable_voc.hash_file(acquire_path)
    for file, digest in registration["artifacts"].items():
        assert portable_voc.hash_file(output / file) == digest
    weights = read(output / registration["candidate"]["weights"])
    assert weights["algorithm"] == "prompt_batch_budget_v1"
    plan = read(output / "PANEL_PLAN.json")
    seeds = plan["seeds"]
    profiles, primaries = {}, tuple(plan["primary_comparisons"])
    assert len(seeds) == 2 and len(primaries) == 2
    assert set(plan["panels"]) == set(acquisition["batches"]) == set(verified["panels"])
    assert list(plan["arms"]) == list(ARMS)
    for name, definition in plan["panels"].items():
        questions = list(map(json.loads, (output / definition["cohort"]).read_text().splitlines()))
        source = verified["panels"][name]
        assert definition["questions"] == len(questions) == source["questions"]
        assert source["checked_batches"] == len(acquisition["batches"][name]) == definition["paired_batches"]
        stats, actual, routes = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
        for batch in definition["schedule"]:
            items = [questions[i] for i in batch["offsets"]]
            ids = [q["id"] for q in items]
            # The actual worker sent only question and category to the router.
            subjects = [{k: q[k] for k in ("question", "category")} for q in items]
            actions, forecast = projected_paths(subjects, weights)
            matched = []
            for seed in seeds:
                suffix = f'{batch["batch"]:03d}-{seed}.json'
                digest = acquisition["batches"][name][suffix]
                path = output / "batches" / name / suffix
                record = checked_receipt(path, digest)
                assert (record["registration"], record["ids"], record["seed"]) == (seal, ids, seed)
                assert record["order"] == batch["order_by_seed"][str(seed)]
                candidate = record["arms"]["candidate"]
                assert actions == [row["entry_action"] for row in candidate["rows"]]
                assert set(forecast) == set(candidate["policy_paths"])
                actual[seed].append((sum(forecast.values()), candidate["generated"]))
                for route, prediction in forecast.items():
                    routes[seed][route].append((prediction, candidate["policy_paths"][route]["generated"]))
                paired = []
                for arm in ARMS:
                    row = record["arms"][arm]
                    n = len(row["rows"])
                    assert n == len(ids)
                    generated, submitted = row["generated"], row["submitted"]
                    paired.append((n, sum(r["correct"] for r in row["rows"]), generated, submitted,
                                   generated + submitted, row["seconds"]))
                matched.append(paired)
            stats[batch["stratum"]].append(matched)
        limits = interval(stats.values())
        totals = np.concatenate([np.asarray(strata) for strata in stats.values()]).sum(axis=0)
        by_seed = {}
        for i, seed in enumerate(seeds):
            known = source["by_seed"][str(seed)]
            for j, arm in enumerate(ARMS):
                recorded = [known["arms"][arm][k] for k in ("n", *METRICS)]
                assert np.array_equal(totals[i, j, :-1], recorded[:-1])
                assert np.isclose(totals[i, j, -1], recorded[-1], rtol=1e-10, atol=1e-10)
            original, candidate = (known["arms"][arm] for arm in ARMS)
            point = ((candidate["correct"] - original["correct"]) * 1000 >= original["n"] and
                     2 * candidate["generated"] <= original["generated"])
            assert point == known["passes"]
            by_seed[str(seed)] = dict(**known, joint_paired95=limits[i], generation_forecast=forecast_error(actual[seed]),
                forecast_by_path={route: forecast_error(cases) for route, cases in sorted(routes[seed].items())})
        assert source["pass_both_seeds"] == all(row["passes"] for row in by_seed.values())
        profiles[name] = dict(role=definition["role"], questions=len(questions), paired_batches=definition["paired_batches"],
                              pass_both_seeds=source["pass_both_seeds"], by_seed=by_seed)
    findings = dict(registration=seal, verified_sha256=portable_voc.hash_file(proof_path),
        runner_sha256=portable_voc.hash_file(Path(__file__)), primary_panels=list(primaries),
        passes_all_primary=all(profiles[name]["pass_both_seeds"] for name in primaries), panels=profiles,
        scope="Use the registered paired point gates on each primary source and seed. Bootstrap full "
              "paired batches within source and stratum, sharing resample indexes across both arms and seeds. "
              "Intervals are descriptive. Forecast WAPE uses pre-generation predictions versus observed "
              "generation at batch level and batch-by-path level; controller inference is included in wall time.")
    destination = output / "INDEPENDENT_COST_REPORT.json"
    staged = destination.with_suffix(".next")
    staged.write_text(json.dumps(findings, indent=2, allow_nan=False) + "\n")
    staged.replace(destination)
    print(json.dumps({name: p["pass_both_seeds"] for name, p in profiles.items()}), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
