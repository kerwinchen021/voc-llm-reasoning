"""Vector figures from completed, audited repeated-sampling comparisons.

No fitting, threshold selection, outcome grading, or frontier optimization is
performed here. Intervals are drawn at their actual percentile endpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.plot_stopping_evidence import setup

TEAL, BLUE, ORANGE = "#087f8c", "#3465a4", "#d58a32"
INK, MUTED = "#233242", "#637585"
COLORS = {"voc": TEAL, "baseline": BLUE, "deer": ORANGE}
NAMES = {"voc": "VoC", "baseline": "Internal control", "deer": "DEER"}


def interval(ax, y, mean, bounds, color):
    """Do not assume a percentile interval contains its point estimate."""
    lo, hi = map(float, bounds)
    require(np.isfinite([mean, lo, hi]).all() and lo <= hi, "Invalid interval")
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot([lo, hi], [y, y], "|", color=color, ms=6)
    ax.plot(mean, y, "o", color=color, ms=5, zorder=3)


def base(ax, title, axis="x"):
    ax.set_title(title, loc="left", pad=12)
    ax.grid(axis=axis)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.6)


def save(fig, destination, name, caption):
    fig.text(.02, .015, caption, ha="left", va="bottom", fontsize=7, color=MUTED)
    for ext in ("pdf", "svg", "png"):
        path = destination / (name + "." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.08, facecolor="white")
        if ext == "svg":
            path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def protocol(audit, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.subplots_adjust(left=.02, right=.98, top=.95, bottom=.14)
    ax.set(xlim=(0, 12), ylim=(0, 5.1))
    ax.axis("off")

    def box(x, y, w, h, title, body, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.06,rounding_size=.09",
                                  lw=.9, ec=color, fc=color + "0C"))
        ax.text(x+w/2, y+h*.72, title, ha="center", va="center", weight="bold", size=7, color=color)
        ax.text(x+w/2, y+h*.30, body, ha="center", va="center", size=6.8, linespacing=1.15)

    def arrow(a, b, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=.85,
                                     color=MUTED, linestyle="--" if dashed else "-"))

    ax.text(0, 4.82, "a   LEARN FROM REPEATED ACTIONS", size=9, weight="bold")
    box(.1, 3.21, 1.67, 1.06, "Identical state", "Question + exact\n128-token prefix")
    for y, title, body, color in ((4.02, "STOP", "Finalize now", TEAL),
                                  (3.17, "CONTINUE", "Cap 256", ORANGE),
                                  (2.32, "CONTINUE", "Cap 384", ORANGE)):
        box(2.45, y, 1.4, .62, title, body, color)
        arrow((1.84, 3.72), (2.37, y+.31))
        arrow((3.92, y+.31), (4.52, 3.72))
    box(4.6, 3.21, 1.93, 1.06, "Record outcomes", "Correctness + full tokens\nIndependent RNG", TEAL)
    box(7.19, 3.21, 1.81, 1.06, "Fit heads",
        f"{audit['questions']['train']} training questions\n{audit['repeats']['train']} repeats / action")
    box(9.65, 3.21, 2.05, 1.06, "Freeze policy",
        f"{audit['questions']['validation']} validation questions\nPrimary choice + mixtures")
    arrow((6.6, 3.74), (7.11, 3.74))
    arrow((9.07, 3.74), (9.57, 3.74))
    ax.axhline(2.04, color="#dce4e9", lw=.75)
    ax.text(0, 1.76, "b   DECIDE ONCE, BEFORE OBSERVING OUTCOMES", size=9, weight="bold")
    box(.1, .55, 1.67, .91, "Observed prefix", "Numeric or frozen\nstate representation")
    box(2.45, .55, 2.75, .91, "Predicted incremental utility",
        r"$\widehat{\Delta p}_a-\lambda\widehat{\Delta T}_a/1024$", TEAL)
    box(5.88, .55, 1.82, .91, "Choose fixed plan", "STOP / 256 / 384")
    box(8.37, .55, 1.29, .91, "Seal", "Decision +\nhashes", MUTED)
    box(10.32, .55, 1.38, .91, "Evaluate",
        f"{audit['questions']['evaluation']} questions\n{audit['repeats']['evaluation']} repeats")
    for left, right in ((1.84, 2.37), (5.27, 5.8), (7.77, 8.29), (9.73, 10.24)):
        arrow((left, 1.0), (right, 1.0))
    ax.plot([10.67, 10.67, 6.79], [3.14, 2.17, 2.17], ls="--", lw=.85, color=MUTED)
    arrow((6.79, 2.17), (6.79, 1.54), dashed=True)
    ax.text(8.6, 2.35, "validation only", size=6.5, color=MUTED, ha="center")
    save(fig, out, "00-repeated-protocol", "One prefix and one decision per question; final-answer allowance: 4,096 tokens for every action.\nThe diagram describes acquisition and selection. It does not imply a measured speedup.")


def primary(metrics, result, out):
    selected = [metrics[k] for k in ("voc", "internal_baseline", "deer")]
    labels, colors = ["VoC", "Internal control", "DEER"], [TEAL, BLUE, ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    fig.subplots_adjust(left=.15, right=.97, top=.79, bottom=.23, wspace=.28)
    fig.suptitle("Validation-frozen policies on new questions", x=.02, ha="left", fontsize=12, weight="bold")
    for ax, field, label, title in zip(axes, ("accuracy", "tokens"),
            ("Final-answer accuracy", "Full generated tokens / question"),
            ("a   Quality", "b   Complete output cost"), strict=True):
        base(ax, title)
        for i, (r, c) in enumerate(zip(selected, colors, strict=True)):
            mean = float(r["accuracy" if field == "accuracy" else "full_tokens"])
            interval(ax, i, mean, [r[field + "_low"], r[field + "_high"]], c)
            ax.annotate(f"{mean:.1%}" if field == "accuracy" else f"{mean:,.1f}",
                        (mean, i), xytext=(0, 10), textcoords="offset points",
                        ha="center", color=c, fontsize=8, weight="bold")
        ax.set_xlabel(label)
        ax.set_ylim(2.55, -.55)
        ax.set_yticks(range(3), labels)
        if field == "accuracy":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_xlim(left=0)
    save(fig, out, "01-frozen-primary", f"{result['questions']} questions × {result['repeats']} repeats; question-clustered 95% intervals.\nDEER cost includes discarded trial answers. Acquisition time is not deployment latency.")


def contrasts(result, audit, out):
    contrasts = [
        ("VoC − internal control", audit["primary_vs_baseline"], TEAL),
        ("VoC − DEER", result["voc_vs_deer"]["difference"], TEAL),
        ("Internal control − DEER", result["internal_baseline_vs_deer"]["difference"], BLUE),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    fig.subplots_adjust(left=.27, right=.98, top=.8, bottom=.24, wspace=.3)
    fig.suptitle("Paired differences, including uncertainty", x=.02, ha="left", fontsize=12, weight="bold")
    for j, ax in enumerate(axes):
        base(ax, "a   Accuracy change" if j == 0 else "b   Tokens saved")
        ax.axvline(0, lw=.8, color=INK)
        for i, (_, c, color) in enumerate(contrasts):
            scale = 100 if j == 0 else -1
            bounds = sorted(v * scale for v in c["ci95"][j])
            interval(ax, i, c["mean"][j] * scale, bounds, color)
        ax.set(ylim=(2.6, -.6), xlabel="Percentage points" if j == 0 else "Generated tokens / question")
        ax.set_yticks(range(3), [c[0] for c in contrasts])
    save(fig, out, "02-paired-differences", "Positive values favor the first method. Two repeats remain clustered within each question.\nIntervals crossing zero do not establish an improvement on that endpoint.")


def budgets(result, audit, out):
    internal = {r["target"]:r["means"] for r in audit["frozen_token_recipes"]}
    rows = [dict(r, means={**internal[r["validation_token_target"]], **r["means"]})
            for r in result["frozen_budgets"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35))
    fig.subplots_adjust(left=.1, right=.97, top=.78, bottom=.27, wspace=.32)
    fig.suptitle("Do validation budgets transfer to new questions?", x=.02, ha="left", fontsize=12, weight="bold")
    for ax, index, title in zip(axes, (1, 0), ("a   Realized cost", "b   Realized accuracy"), strict=True):
        base(ax, title, axis="y")
        for family in ("voc", "baseline", "deer"):
            available = [r for r in rows if family in r["means"]]
            if not available:
                continue
            x = [r["validation_token_target"] for r in available]
            y = [r["means"][family][index] for r in available]
            ax.plot(x, y, marker="o", ms=4, lw=1.4, color=COLORS[family], label=NAMES[family])
        ax.set_xlabel("Token target on validation questions")
    if rows:
        targets = [r["validation_token_target"] for r in rows]
        axes[0].plot([min(targets), max(targets)], [min(targets), max(targets)],
                     color=MUTED, ls=":", lw=.8, label="No budget drift")
    axes[0].set_ylabel("Actual full tokens / question")
    axes[1].set_ylabel("Final-answer accuracy")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in axes:
        ax.set_xticks([r["validation_token_target"] for r in rows])
    axes[0].legend(loc="best", frameon=False, fontsize=7)
    save(fig, out, "03-budget-transfer", "Mixture weights are frozen on validation; missing points were infeasible there.\nThese are transferred recipes, not exactly matched evaluation budgets or test-selected frontiers.")


def diagnostics(audit, cv, out, training_diagnostic=None):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig.subplots_adjust(left=.1, right=.97, top=.77, bottom=.25, wspace=.35)
    fig.suptitle("What did repeated labels and features learn?", x=.02, ha="left", fontsize=12, weight="bold")
    base(axes[0], "a   Training-only model selection", axis="y")
    for mode, color in (("numeric", BLUE), ("semantic", TEAL)):
        points = sorted([r for r in cv if r["mode"] == mode], key=lambda r:r["alpha"])
        axes[0].plot([r["alpha"] for r in points], [r["net_gain_mse"] for r in points],
                     "o-", ms=4, color=color, label=mode.title())
    axes[0].set(xscale="log", xlabel="Ridge regularization", ylabel="Question-level OOF gain MSE")
    if training_diagnostic is not None:
        require(training_diagnostic["training_only"] and not training_diagnostic["evaluation_answers_read"],
                "Require a training-only diagnostic")
        axes[0].axhline(training_diagnostic["controls"]["fold_mean_gain"]["gain_mse"],
                        color=MUTED, ls="--", lw=1, label="Fold-mean control")
    axes[0].legend(frameon=False, fontsize=7)
    base(axes[1], "b   Held-out gain prediction", axis="y")
    models = audit["heldout_prediction"]
    keys = [k for k in ("numeric", "semantic", "single_repeat") if k in models]
    axes[1].bar(np.arange(len(keys)), [models[k]["net_gain_mse"] for k in keys],
                width=.55, color=[BLUE, TEAL, ORANGE][:len(keys)], alpha=.85)
    axes[1].set_xticks(range(len(keys)), [k.replace("_", "\n").title() for k in keys])
    axes[1].set_ylabel("Gain prediction MSE")
    axes[1].set_ylim(bottom=0)
    save(fig, out, "04-controller-diagnostics", "The primary feature family is selected using training folds only. Lower MSE is better.\nSingle-repeat uses the chosen family/regularization; this ablation is descriptive, not retuned on evaluation.")


def draw(source, destination, training_diagnostic=None):
    source, destination = Path(source), Path(destination)
    result = json.loads((source / "RESULTS.json").read_text())
    audit = json.loads((source / "pilot-audit/AUDIT.json").read_text())
    cv = json.loads((source / "pilot-audit/training-cv.json").read_text())
    require(result["status"] == "complete_real_audited", "Require complete audited external results")
    require(audit["status"] == "audited" and audit["fixture_only"] is False, "Reject fixture evidence")
    require(result["questions"] == audit["questions"]["evaluation"], "Mismatched study sizes")
    with (source / "policy-metrics.csv").open() as stream:
        metrics = {row["policy"]: row for row in csv.DictReader(stream)}
    destination.mkdir(parents=True, exist_ok=True)
    setup()
    protocol(audit, destination)
    primary(metrics, result, destination)
    contrasts(result, audit, destination)
    budgets(result, audit, destination)
    diagnostic = json.loads(Path(training_diagnostic).read_text()) if training_diagnostic else None
    diagnostics(audit, cv, destination, diagnostic)
    inputs = [source / p for p in ("RESULTS.json", "policy-metrics.csv", "pilot-audit/AUDIT.json", "pilot-audit/training-cv.json")]
    provenance = dict(source_sha256={str(p.relative_to(source)):digest(p) for p in inputs},
                      script_sha256=digest(__file__), fixture_only=False,
                      outputs={p.name:digest(p) for p in sorted(destination.iterdir()) if p.suffix in (".pdf", ".svg", ".png")},
                      scope="Descriptive plots of validation-frozen audited policies; no deployment-speedup inference.")
    if training_diagnostic:
        provenance["training_diagnostic_sha256"] = digest(training_diagnostic)
    (destination / "FIGURE_PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--training-diagnostic")
    args = parser.parse_args()
    print(json.dumps(draw(args.source, args.destination, args.training_diagnostic), indent=2))
