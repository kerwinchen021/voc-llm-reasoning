"""Render the two independent MATH-500 cohorts from the scored evaluation files."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
BLUE = "#165a87"
AMBER = "#a34e12"
INK = "#172c3b"
MUTED = "#516775"


def read(path):
    return json.loads(path.read_text())


def point(ax, entry, method, size=59):
    learned = method.startswith("voc_")
    xy = (entry["generated_tokens"], 100 * entry["accuracy"])
    ax.scatter(*xy, s=size, marker="o" if learned else "s",
               facecolor=BLUE if learned else AMBER, edgecolor="white", linewidth=.9,
               zorder=5)
    return xy


def label(ax, text, xy, where, color, align="left"):
    ax.annotate(text, xy=xy, xytext=where, ha=align, va="center", fontsize=10,
                color=color, linespacing=1.3,
                arrowprops=dict(arrowstyle="-", color=color, lw=.8,
                                shrinkA=3, shrinkB=4))


def main():
    earlier = read(HERE.parent / "v68-math500-20261203/holdout/report/summary.json")["methods"]
    test = read(HERE / "test/report/summary.json")["methods"]
    comparison = read(HERE / "test/comparison.json")
    interval = comparison["paired_metrics"]["v68_minus_fixed_accuracy_pp"]
    fixed = comparison["selected_method"]
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                         "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.0, 5.85), sharey=True)
    fig.subplots_adjust(left=.07, right=.98, top=.78, bottom=.25, wspace=.13)
    fig.text(.07, .93, "Accuracy and generation cost on MATH-500",
             fontsize=23, fontweight="bold", ha="left")
    fig.text(.07, .865, "Qwen3-0.6B   /   Two paired inference seeds per question",
             color=MUTED, fontsize=12)

    for ax, title, methods in [(left, "Earlier holdout", earlier), (right, "Matched-cost test", test)]:
        sizes = {item["questions"] for item in methods.values()}
        assert len(sizes) == 1
        ax.set_title(f"{title}   ·   {sizes.pop()} questions", loc="left",
                     fontsize=13, fontweight="bold", pad=12)
        ax.set_ylim(0, 62)
        ax.set_yticks(range(0, 61, 10))
        ax.set_xlabel("Mean generated tokens per attempt", labelpad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e7", linewidth=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a8b5bd")
        ax.tick_params(axis="both", length=0, pad=4)
    left.set_ylabel("Accuracy (%)", labelpad=5)
    left.set_xlim(75, 500)
    left.set_xticks([100, 200, 300, 400, 500])
    coincident = ("no_early_exit", "voc_accuracy_first")
    shared = [(earlier[m]["generated_tokens"], earlier[m]["accuracy"]) for m in coincident]
    assert shared[0] == shared[1]
    # Nested markers retain both methods where their coordinates coincide.
    point(left, earlier[coincident[0]], coincident[0], 154)
    shared_xy = point(left, earlier[coincident[1]], coincident[1], 45)
    label(left, "v68 accuracy-first and no early exit", shared_xy, (483, 57), INK, "right")
    for method, name, where in [
            ("confidence_w16_p90", "Confidence early stop", (124, 11)),
            ("fixed_cap_256", "Fixed cap 256", (213, 29)),
            ("voc_token_first", "v68 token-first", (274, 41)),
            ("voc_balanced", "v68 balanced", (267, 51))]:
        xy = point(left, earlier[method], method)
        label(left, name, xy, where, BLUE if method.startswith("voc_") else AMBER)

    right.set_xlim(340, 450)
    right.set_xticks([340, 360, 380, 400, 420, 440])
    voc = test["voc_token_first"]
    center = voc["generated_tokens"]
    right.axvspan(.95 * center, 1.05 * center, color="#e8f0f2", zorder=0)
    for method, name, where, align in [
            ("voc_token_first", "v68 token-first", (346, 51), "left"),
            (fixed, f"Fixed cap {fixed.split('_')[-1]}", (446, 30), "right")]:
        e = test[method]
        xy = point(right, e, method)
        label(right, f"{name}\n{e['accuracy']:.0%} · {e['generated_tokens']:.1f} tokens",
              xy, where, BLUE if method.startswith("voc_") else AMBER, align)
    low, high = interval["ci95"]
    fig.text(.07, .105,
             f"v68 accuracy exceeded the fixed cap by {interval['estimate']:.1f} percentage points "
             f"on the 100-question test (paired 95% CI {low:+.1f} to {high:+.1f}).",
             fontweight="bold", fontsize=11)
    fig.text(.07, .054, "Shading marks the prespecified ±5% token tolerance around v68. "
             "Each panel uses its own question set and horizontal scale.", fontsize=10, color=MUTED)
    fig.savefig(HERE / "test/accuracy-cost.png", dpi=195, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
