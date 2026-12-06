"""Report the 123-question replication of the randomized-stopping comparison."""
import importlib.util
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

import numpy as np


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "v68-randomized-stopping"
CALIBRATION_SHA = "d518e8f827f12034e2cfa92c885779d6bf3ce6a4f596e20e56befcc7cdca7c95"
PREVIOUS_COMPARISON_SHA = "a4398b8c539451471eb07bb74d275caf7312818c3fad5bb57eef4a705d2fd516"
SEED = 20261206
DRAWS = 20_000


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load_script(PREVIOUS / "analyze.py")
design = load_script(PREVIOUS / "prepare.py")
matched = old.matched
VOC, RANDOM, FULL = old.METHODS


def validate_cohort(root, ids, summary, device):
    directory = root / "test"
    prior = matched.read_json(PREVIOUS / "test/comparison.json")
    calibration = matched.read_json(PREVIOUS / "dev/calibration.json")
    if (matched.digest((PREVIOUS / "test/comparison.json").read_bytes()) != PREVIOUS_COMPARISON_SHA
            or matched.digest((PREVIOUS / "dev/calibration.json").read_bytes()) != CALIBRATION_SHA):
        raise ValueError("The original comparison or its development calibration has changed")
    matched_root = ROOT.parent / "v68-fixed-budget-transfer"
    base = matched.read_json(matched_root / "cohorts.json")
    exposed = set(base["excluded_ids_sorted"])
    for group in (matched_root / "dev", matched_root / "test", PREVIOUS / "test"):
        exposed.update((group / "ids.txt").read_text().splitlines())
    if len(exposed) != 377 or len(ids) != 123 or exposed.intersection(ids):
        raise ValueError("Replication IDs overlap an earlier experiment or the cohort is incomplete")
    probability = Fraction(calibration["mix_probability_exact"])
    quota = int(len(ids) * probability + Fraction(1, 2))
    schedules = {s: design.allocate(ids, quota, design.DEPTHS, "test", s) for s in old.SEEDS}
    plan_file = directory / "plan.json"
    if matched.read_json(plan_file) != design.make_plan(ids, old.METHODS, schedules):
        raise ValueError("The schedule disagrees with the frozen random policy")
    plan_sha = matched.digest(plan_file.read_bytes())
    q_sha = matched.digest((directory / "questions.jsonl").read_bytes())
    if device != prior["device"]:
        raise ValueError("Replication device and precision differ from the previous comparison")
    for method in old.METHODS:
        before = prior["methods"][method]
        current = summary["methods"][method]
        version = current["policy_version"]
        if (current["model_revision"] != before["model_revision"]
                or version.partition("|plan:")[0] != before["policy_version"].partition("|plan:")[0]
                or f"|plan:{plan_sha}|questions:{q_sha}|" not in version):
            raise ValueError(f"Unmatched model, policy or inference inputs for {method}")
    return prior, quota, plan_sha


def paired_contrast(candidate, reference):
    n = len(candidate)
    if n != len(reference) or candidate.shape != reference.shape:
        raise ValueError("Unpaired input arrays")
    rng = np.random.default_rng(SEED)
    observations = np.column_stack((candidate[:, 0] - reference[:, 0], candidate[:, 1],
                                    reference[:, 1], candidate[:, 2] - reference[:, 2]))

    def metrics(means):
        delta, candidate_gen, reference_gen, time = means.T
        return np.array([100 * delta, candidate_gen - reference_gen,
                         100 * (reference_gen - candidate_gen) / candidate_gen, time]).T

    point = metrics(observations.mean(axis=0))
    chunks = []
    for start in range(0, DRAWS, 500):
        indices = rng.integers(0, n, size=(min(500, DRAWS - start), n))
        chunks.append(metrics(observations[indices].mean(axis=1)))
    low, high = np.percentile(np.concatenate(chunks), [2.5, 97.5], axis=0)
    names = ("accuracy_delta_pp", "generated_token_delta", "reference_minus_candidate_token_pct", "wall_seconds_delta")
    return {k: {"estimate": float(p), "ci95": [float(lo), float(hi)]}
            for k, p, lo, hi in zip(names, point, low, high)}


def method_stats(ids, raw, grades, summary):
    methods = {}
    for method in old.METHODS:
        keys = [(q, s, method) for q in ids for s in old.SEEDS]
        stops = [k for k in keys if raw[k]["action"] == "stop"]
        depths = [raw[k]["answer_tokens"] for k in stops]
        methods[method] = {
            **summary["methods"][method],
            "correct": sum(grades[k] for k in keys),
            "generated_token_sum": sum(raw[k]["generated_tokens"] for k in keys),
            "realized_stops": len(stops),
            "scheduled_stops": sum(raw[k]["assigned_stop_depth"] is not None for k in keys),
            "mean_stop_depth": mean(depths) if depths else None,
            "median_stop_depth": median(depths) if depths else None,
            "stopped_vs_full": old.outcomes((grades[k], grades[(k[0], k[1], FULL)]) for k in stops),
        }
    return methods


def result_text(result):
    m = result["methods"]
    p = result["paired_contrasts"][f"{VOC}_vs_{RANDOM}"]
    discord = result["primary_paired_outcomes"]
    combined = result["descriptive_two_cohort_summary"]
    lines = [
        "# Replication of learned versus random stopping on MATH-500", "",
        "The replication covers the remaining 123 eligible questions. All three policies used the same frozen "
        "Qwen3-0.6B checkpoint, a 512-token answer limit, and two paired inference seeds. The development-derived "
        "random policy assigned 29 early-stop schedules per seed before inference. Actual end-to-end time includes controller overhead.", "",
        "| Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Input + generated / attempt | Wall s / attempt | Controller s / attempt |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in old.METHODS:
        v = m[method]
        lines.append(f"| {old.NAMES[method]} | {v['correct']}/{v['attempts']} | {v['accuracy']:.2%} | "
                     f"{v['generated_tokens']:.2f} | {v['total_tokens']:.2f} | {v['wall_seconds']:.3f} | {v['controller_seconds']:.4f} |")
    lines += ["", "## Independent replication", "", result["conclusion"], "",
              "| Paired quantity | Estimate [95% interval] |", "| --- | ---: |"]
    for label, k in (("v68 minus random accuracy (percentage points)", "accuracy_delta_pp"),
                     ("v68 minus random generated tokens", "generated_token_delta"),
                     ("Random minus v68 tokens (% of v68)", "reference_minus_candidate_token_pct"),
                     ("v68 minus random wall seconds", "wall_seconds_delta")):
        lines.append(f"| {label} | {old.format_ci(p[k])} |")
    lines += ["", f"Only v68 was correct on {discord['wins']} paired attempts, only random on {discord['losses']}, "
              f"both on {discord['both_correct']}, and neither on {discord['both_incorrect']}. "
              "The primary claim requires an observed random/v68 token ratio between 0.95 and 1.05 inclusive "
              "and a strictly positive lower paired accuracy bound. Each of 20,000 bootstrap draws resamples "
              "123 questions with both seeds and all three policies together.", "",
              "## Secondary comparisons with early exit disabled", "",
              "| Policy minus full 512 | Accuracy difference, pp [95% interval] | Generated-token difference [95% interval] | Wall-time difference, s [95% interval] |",
              "| --- | ---: | ---: | ---: |"]
    for method in (VOC, RANDOM):
        stats = result["paired_contrasts"][f"{method}_vs_{FULL}"]
        lines.append(f"| {old.NAMES[method]} | {old.format_ci(stats['accuracy_delta_pp'])} | "
                     f"{old.format_ci(stats['generated_token_delta'])} | {old.format_ci(stats['wall_seconds_delta'])} |")
    lines += ["", "| Policy | Actual STOPs | Correct only when stopped | Correct only when continued | Both correct | Both wrong |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in (VOC, RANDOM):
        o = m[method]["stopped_vs_full"]
        lines.append(f"| {old.NAMES[method]} | {o['pairs']} | {o['wins']} | {o['losses']} | "
                     f"{o['both_correct']} | {o['both_incorrect']} |")
    lines += ["", "Each actual STOP is compared with the full-512 run on that same question and seed. "
              "A natural finish can preempt a scheduled random STOP.", "", "## Two-cohort descriptive summary", "",
              "The decision to replicate followed inspection of the first 100 questions. These totals describe "
              "both cohorts together across 223 distinct questions and 446 attempts per policy. The primary "
              "inference above uses the 123 replication questions alone.", "",
              "| Policy | Correct / attempts | Accuracy | Generated tokens / attempt |",
              "| --- | ---: | ---: | ---: |"]
    for method, v in combined.items():
        lines.append(f"| {old.NAMES[method]} | {v['correct']}/{v['attempts']} | {v['accuracy']:.2%} | {v['generated_tokens']:.2f} |")
    lines += ["", "[Replication protocol](../PROTOCOL.md) · [Test assignments](plan.json) · "
              "[Per-attempt results](report/per_attempt.csv) · [Comparison data](comparison.json) · "
              "[First 100-question report](../../v68-randomized-stopping/test/RESULTS.md)", ""]
    return "\n".join(lines)


def report(root):
    directory = root / "test"
    ids, data, summary, device = matched.load_stage(directory, 123, old.METHODS)
    prior, quota, plan_sha = validate_cohort(root, ids, summary, device)
    raw, grades = old.audit_schedule(directory, ids)
    methods = method_stats(ids, raw, grades, summary)
    contrasts = {f"{m}_vs_{r}": paired_contrast(data[m], data[r])
                 for m, r in ((VOC, RANDOM), (VOC, FULL), (RANDOM, FULL))}
    vt, rt = (methods[m]["generated_token_sum"] for m in (VOC, RANDOM))
    budget_ok = 20 * abs(rt - vt) <= vt
    lo, hi = contrasts[f"{VOC}_vs_{RANDOM}"]["accuracy_delta_pp"]["ci95"]
    if not budget_ok:
        conclusion = "The realized token gap exceeded the prespecified 5% tolerance. The replication is inconclusive for the matched-cost claim."
    elif lo > 0:
        conclusion = "The policies met the cost tolerance and the paired accuracy interval favored learned stopping on the replication cohort."
    elif hi < 0:
        conclusion = "The policies met the cost tolerance and the paired accuracy interval favored random stopping on the replication cohort."
    else:
        conclusion = "The policies met the cost tolerance and the paired accuracy interval included zero. A learned-stopping advantage remains uncertain."
    combined = {}
    for method, current in methods.items():
        earlier = prior["methods"][method]
        n = current["attempts"] + earlier["attempts"]
        correct = current["correct"] + earlier["correct"]
        combined[method] = {"attempts": n, "correct": correct, "accuracy": correct / n,
                            "generated_tokens": (current["generated_token_sum"] + earlier["generated_token_sum"]) / n}
    result = {
        "methods": methods, "question_count": len(ids), "seeds": old.SEEDS, "device": device,
        "paired_contrasts": contrasts, "budget_matched": budget_ok, "conclusion": conclusion,
        "learned_stopping_advantage_supported": budget_ok and lo > 0,
        "primary_paired_outcomes": old.outcomes((grades[q, s, VOC], grades[q, s, RANDOM]) for q in ids for s in old.SEEDS),
        "descriptive_two_cohort_summary": combined, "bootstrap": {"unit": "question", "draws": DRAWS, "seed": SEED},
        "plan_sha256": plan_sha, "calibration_sha256": CALIBRATION_SHA, "previous_comparison_sha256": PREVIOUS_COMPARISON_SHA,
        "runs_sha256": summary["runs_sha256"], "test_ids_sha256": summary["selected_ids_sha256"], "scheduled_per_seed": quota,
    }
    matched.freeze_json(directory / "comparison.json", result)
    matched.freeze(directory / "RESULTS.md", result_text(result))
    return result


if __name__ == "__main__":
    print(report(ROOT)["conclusion"])
