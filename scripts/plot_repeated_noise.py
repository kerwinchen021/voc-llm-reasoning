"""Render recorded repeated-label noise diagnostics without simulated results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


def render(source: Path, output: Path):
    raw = json.loads(source.read_text())
    reports = raw["reports"]
    names = ["Constant", "Numeric", "Semantic", "Single repeat"]
    keys = ["numeric", "semantic", "single_repeat"]
    noise = reports["numeric"]["estimated_sampling_noise"]
    residual = [reports["numeric"]["reference_noise_corrected_mse"]] + [reports[k]["noise_corrected_mse"] for k in keys]
    observed = [reports["numeric"]["reference_observed_mse"]] + [reports[k]["observed_mse"] for k in keys]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelcolor": "#26364A", "text.color": "#26364A",
                         "xtick.color": "#43536A", "ytick.color": "#43536A",
                         "axes.edgecolor": "#C3CFDD", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.7), gridspec_kw={"width_ratios": [1, 1.05]})
    fig.subplots_adjust(left=.13, right=.98, top=.74, bottom=.31, wspace=.72)
    colors = ["#3268A8", "#00899C", "#00899C", "#E28B2B"]
    ax = axes[0]; y = np.arange(4)
    ax.barh(y, [noise] * 4, color="#CCD7E5", height=.55, label="Estimated sampling noise")
    ax.barh(y, residual, left=[noise] * 4, color=colors, height=.55, label="Noise-corrected point estimate")
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, .095)
    ax.set_xticks([0, .04, .08]); ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("Squared prediction error")
    for i, value in enumerate(observed):
        ax.text(value + .0015, i, f"{value:.3f}", va="center", fontsize=8)
    ax.set_title("a   Error against two-repeat labels", loc="left", fontsize=10, weight="bold", pad=14)
    ax = axes[1]; ax.axvline(0, color="#69798C", linewidth=1, zorder=1)
    for i, key in enumerate(keys):
        row = reports[key]; mean = row["paired_mse_difference"]
        lo, hi = row["paired_difference_question_bootstrap_ci95"]
        ax.errorbar(mean, i, xerr=np.array([[mean-lo], [hi-mean]]), fmt="o", color=colors[i+1],
                    elinewidth=1.8, capsize=3, markersize=5, zorder=3)
    ax.set_yticks(range(3), names[1:]); ax.invert_yaxis(); ax.set_ylim(2.6, -.6)
    ax.set_xlim(-.01, .012); ax.set_xticks([-.01, 0, .01]); ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("MSE difference versus constant")
    ax.set_title("b   Paired model comparisons", loc="left", fontsize=10, weight="bold", pad=14)
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.grid(axis="x", color="#E7EDF4", linewidth=.7); ax.set_axisbelow(True)
    fig.text(.025, .93, "Sampling noise explains much of the observed error", fontsize=14, weight="bold")
    fig.text(.025, .865, "96 previously evaluated questions · two action repeats · constant fitted on training only", fontsize=9, color="#60758D")
    fig.text(.13, .12, "Gray: estimated repeat noise. Colored: residual estimate.\nDecomposition is conditional on each sampled prefix.", fontsize=8, color="#60758D")
    fig.text(.61, .12, "Negative favors the learned predictor.\nAll paired 95% intervals cross zero.", fontsize=8, color="#60758D")
    fig.text(.025, .025, "Post-hoc diagnostic; no established predictive advantage. Noise-corrected estimates are not clipped at zero.", fontsize=8, color="#60758D")
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for suffix in ("pdf", "svg", "png"):
        p = output / ("noise-and-paired-risk." + suffix)
        fig.savefig(p, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.12)
        files.append(p)
    plt.close(fig)
    receipt = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                   source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   notes="Only recorded data and recorded question-bootstrap intervals; no invented samples or interval simulation.",
                   files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (output / "PROVENANCE.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.source, args.output)
