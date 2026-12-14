"""Plot the accuracy-token trade-off of a train_eval.py output (default: the committed Qwen3-0.6B development results).
Usage: python plot_results.py [TRAIN_EVAL_OUT.json] [--out ../figures/dev_tradeoff.png] [--title TEXT]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BASE_KEYS = ("v60-no-early-exit", "v60（不退出）", "v60-ref")   # no-early-exit baseline, current and older key names


def load_summary(path):
    try:
        return json.loads(Path(path).read_text())["summary"]
    except FileNotFoundError:
        raise SystemExit(f"plot_results.py: error: {path} not found")
    except (KeyError, json.JSONDecodeError):
        raise SystemExit(f"plot_results.py: error: {path} is not a train_eval.py output (no 'summary')")


def plot(S, out, title):
    any_ = next(iter(S.values()))
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=200)
    caps = sorted((float(k.split("|")[1]), v) for k, v in S.items() if k.startswith("fixed-cap|"))
    if caps:
        ax.plot([v["tok"] for _, v in caps], [v["acc"] for _, v in caps], "o--", color="0.55", label="fixed answer cap")
        for c, v in caps:
            ax.annotate(f"{int(c)}", (v["tok"], v["acc"]), textcoords="offset points", xytext=(4, -10), fontsize=7, color="0.4")
    ours = sorted((float(k.split("|")[1]), v) for k, v in S.items() if k.startswith("PG-greedy|"))
    if ours:
        ax.plot([v["tok"] for _, v in ours], [v["acc"] for _, v in ours], "o-", color="#c8371e", lw=2, label="VoC v68 (λ sweep)")
        place = {0: ((0, -13), "center"), 1: ((-4, 6), "right")}       # smallest two lambdas sit close together
        for i, (lam, v) in enumerate(ours):
            off, ha = place.get(i, ((6, 4), "left"))
            ax.annotate(f"λ={lam:g}", (v["tok"], v["acc"]), textcoords="offset points", xytext=off, fontsize=7,
                        color="#c8371e", ha=ha)
    base = next((S[k] for k in BASE_KEYS if k in S), None)
    if base:
        ax.plot(base["tok"], base["acc"], "s", color="black", label="no early exit")
    ax.plot(any_["o70_tok"], any_["o70_acc"], "D", color="#1f5fa8", label="reference (Original70)")
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 4, 5, 6, 8)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel("average generated tokens per question (log scale)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("summary", nargs="?", default=str(REPO / "results/dev_qwen3_0.6b.json"))
    ap.add_argument("--out", default=str(REPO / "figures/dev_tradeoff.png"))
    ap.add_argument("--title", default="Qwen3-0.6B development set (4,400 runs, out-of-fold)")
    a = ap.parse_args()
    plot(load_summary(a.summary), a.out, a.title)


if __name__ == "__main__":
    main()
