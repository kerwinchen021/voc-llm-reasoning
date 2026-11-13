#!/usr/bin/env python3
"""Create the native scientific figures used by the 2026-11-12 history PDF.

Only saved measurements/development predictions are read. No inference, fitting,
cloud API, or paid work is performed. Run with a Python with matplotlib/scipy.
"""
from pathlib import Path
import csv
import json
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/pdfs/voc-report"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mplcache"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from scipy.optimize import linprog
from matplotlib.lines import Line2D

FONT = FontProperties(fname="/Library/Fonts/Arial Unicode.ttf")
plt.rcParams.update({"font.family": FONT.get_name(), "font.size": 10,
                     "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#18334b",
                     "text.color": "#18334b", "xtick.color": "#526578",
                     "ytick.color": "#526578", "grid.color": "#dce5ed",
                     "figure.facecolor": "white", "savefig.facecolor": "white"})
NAVY, TEAL, RED, GREY = "#18334b", "#008c91", "#bd414b", "#91a1af"


def load(cohort):
    folder = "advantage-voc-20261112" if cohort == "A" else "advantage-replication-20261112"
    with (ROOT / "artifacts" / folder / "figures/measurements.csv").open() as f:
        records = list(csv.DictReader(f))
    for row in records:
        row["id"] = row["configuration_id"].split("::")[-1]
        for k in ("accuracy", "full_generated_tokens", "gpu_usd_per_query", "request_latency_mean_seconds"):
            row[k] = float(row[k])
        row["cost"] = row["gpu_usd_per_query"] * 1000
        row["positive"] = (row["id"].startswith("AdvantageVoC_price_")
                           and float(row["id"].split("_price_")[1].split("_batch_")[0]) > 0)
    assert len(records) == 22 and sum(r["positive"] for r in records) == 8
    return records


def short_name(row):
    s = row["id"].replace("_batch_8", "")
    return s


def chosen(rows, fragment):
    return next(r for r in rows if fragment in r["id"])


def frontier(rows, key):
    """Attainable accuracy under a resource cap, allowing policy mixtures."""
    x = np.array([r[key] for r in rows])
    y = np.array([r["accuracy"] for r in rows])
    grid = np.linspace(x.min(), x.max(), 150)
    val = []
    for t in grid:
        res = linprog(-y, A_ub=x[None, :], b_ub=[t], A_eq=np.ones((1, len(x))), b_eq=[1], bounds=(0, None), method="highs")
        val.append(-100 * res.fun if res.success else np.nan)
    return grid, val


def finish(fig, name):
    fig.savefig(OUT / name, dpi=210, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def comparison():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.25), sharey=True)
    for cohort, ax in zip(("A", "B"), axes):
        rows = load(cohort)
        for positive, color, marker in ((False, GREY, "o"), (True, TEAL, "D")):
            sub = [r for r in rows if r["positive"] == positive]
            ax.scatter([r["cost"] for r in sub], [100*r["accuracy"] for r in sub],
                       s=25, c=color, marker=marker, alpha=.8, edgecolors="white", linewidths=.4, zorder=3)
            xx, yy = frontier(sub, "cost")
            ax.plot(xx, yy, color=color, linewidth=1.7, alpha=.9)
        for fragment, label, offset, color in [
            ("Fixed_512_", "Fixed512", (-2, -21), NAVY),
            ("price_0.05_", "primary .05", (4, 9), RED),
            ("price_0.2_", "secondary .20", (4, -19), TEAL),
        ]:
            row = chosen(rows, fragment)
            ax.scatter(row["cost"], 100*row["accuracy"], c=color, s=48, edgecolors="white", linewidths=.7, zorder=4)
            ax.annotate(label, (row["cost"], 100*row["accuracy"]), xytext=offset,
                        textcoords="offset points", fontsize=8.2, color=color)
        ax.set_title(f"{cohort}64 | " + ("首次独立测试" if cohort == "A" else "冻结复核"), fontproperties=FONT, fontsize=12, loc="left", pad=12)
        ax.set_xlabel("GPU费用 / 1,000题 (USD)", fontproperties=FONT)
        ax.grid(alpha=.65, zorder=0)
        ax.set_ylim(58, 88)
        ax.tick_params(labelsize=8.5)
    axes[0].set_ylabel("准确率 (%)", fontproperties=FONT)
    legend = [Line2D([0], [0], marker="o", color=GREY, label="全部对照前沿", markersize=5),
              Line2D([0], [0], marker="D", color=TEAL, label="正price VoC前沿", markersize=5),
              Line2D([0], [0], marker="o", color=RED, label="预登记主配置", linestyle="None", markersize=5)]
    fig.legend(handles=legend, loc="lower center", ncol=3, prop=FontProperties(fname=FONT.get_file(), size=8.5), frameon=False)
    fig.subplots_adjust(bottom=.25, left=.10, right=.98, wspace=.12, top=.9)
    finish(fig, "ab_cost_accuracy.png")


def joint_surface():
    rows = load("B")
    x = np.linspace(.29, 1.39, 47)
    y = np.linspace(10, 37, 43)
    xx, yy = np.meshgrid(x, y)
    zlist = []
    for positive in (False, True):
        sub = [r for r in rows if r["positive"] == positive]
        a = np.array([r["accuracy"] for r in sub])
        constraints = np.array([[r["cost"] for r in sub], [r["request_latency_mean_seconds"] for r in sub]])
        zz = np.full(xx.shape, np.nan)
        for ij in np.ndindex(xx.shape):
            res = linprog(-a, A_ub=constraints, b_ub=[xx[ij], yy[ij]],
                          A_eq=np.ones((1, len(a))), b_eq=[1], bounds=(0, None), method="highs")
            if res.success:
                zz[ij] = -100*res.fun
        zlist.append(zz)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.45), sharex=True, sharey=True)
    levels = [60, 65, 70, 72.5, 75, 77.5, 80, 82.5, 85]
    for positive, zz, ax, title in zip((False, True), zlist, axes, ("14个实测对照", "8个正price VoC配置")):
        ax.set_facecolor("#edf0f3")
        filled = ax.contourf(xx, yy, np.ma.masked_invalid(zz), levels=levels, cmap="Blues", vmin=60, vmax=85)
        cs = ax.contour(xx, yy, np.ma.masked_invalid(zz), levels=[65, 70, 75, 77.5, 80], colors="#427fa6", linewidths=.7)
        ax.clabel(cs, fontsize=7, fmt="%g%%", inline=True)
        sub = [r for r in rows if r["positive"] == positive]
        ax.scatter([r["cost"] for r in sub], [r["request_latency_mean_seconds"] for r in sub],
                   s=18, c=NAVY if not positive else TEAL, edgecolors="white", linewidths=.4, zorder=4)
        ax.set_title(title, fontproperties=FONT, fontsize=11.5, loc="left", pad=10)
        # The red point is a shared cap, not a fictitious optimal VoC curve.
        fixed = chosen(rows, "Fixed_512_")
        ax.scatter(fixed["cost"], fixed["request_latency_mean_seconds"], marker="+", c=RED, s=80, linewidths=1.6, zorder=5)
        ax.set_xlabel("GPU费用上限 / 1,000题 (USD)", fontproperties=FONT, fontsize=9)
        ax.tick_params(labelsize=8.5)
    axes[0].set_ylabel("平均响应时间上限 (秒/题)", fontproperties=FONT, fontsize=9)
    cax = fig.add_axes([.22, .11, .57, .032])
    cb = fig.colorbar(filled, cax=cax, orientation="horizontal", ticks=[60, 65, 70, 75, 80, 85])
    cb.ax.tick_params(labelsize=8)
    cb.set_label("可达准确率 (%) | 全批次策略混合估计", fontproperties=FONT, fontsize=8.5)
    fig.subplots_adjust(left=.10, right=.98, top=.90, bottom=.27, wspace=.12)
    finish(fig, "b64_joint_contours.png")
    # Numerical identity checks against the saved primary report, not new experiments.
    def max_a(sub, c, l):
        a = np.array([r["accuracy"] for r in sub])
        res = linprog(-a, A_ub=[[r["cost"] for r in sub], [r["request_latency_mean_seconds"] for r in sub]],
                      b_ub=[c, l], A_eq=np.ones((1,len(a))), b_eq=[1], bounds=(0,None), method="highs")
        return -res.fun if res.success else None
    fixed, primary = chosen(rows, "Fixed_512_"), chosen(rows, "price_0.05_")
    checks = {}
    for label, cap in (("Fixed512", fixed), ("Primary", primary)):
        v = [max_a([r for r in rows if r["positive"] == p], cap["cost"], cap["request_latency_mean_seconds"]) for p in (False, True)]
        checks[label] = {"baseline_accuracy":v[0], "voc_accuracy":v[1], "gap_pp":100*(v[1]-v[0])}
    assert abs(checks["Fixed512"]["gap_pp"] + 7.67655) < .001
    assert abs(checks["Primary"]["gap_pp"] + 3.03168) < .001
    (OUT / "figure_numeric_checks.json").write_text(json.dumps(checks, indent=2)+"\n")


def latest_development():
    d = json.loads((ROOT / "artifacts/stop-gain-lora-20261112/DEVELOPMENT_REPORT.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.85), gridspec_kw={"width_ratios":[1.1,1]})
    ax = axes[0]
    base = d["baseline"]
    pts = d["operating_points"]
    ax.scatter([r["mc_full_generated_tokens"] for r in base], [100*r["mc_accuracy"] for r in base], c=GREY, s=9, alpha=.45, label="312个开发对照")
    ax.plot([r["mc_full_generated_tokens"] for r in pts], [100*r["mc_accuracy"] for r in pts], color=TEAL, marker="D", ms=4, lw=1.6, label="新STOP收益LoRA")
    ref=d["reference"]
    ax.scatter(ref["mc_full_generated_tokens"],100*ref["mc_accuracy"], c=RED, s=45, zorder=5, label="Fixed512开发MC")
    ax.set_xlabel("平均完整生成tokens / 题", fontproperties=FONT, fontsize=9)
    ax.set_ylabel("开发MC准确率 (%)", fontproperties=FONT, fontsize=9)
    ax.set_title("预算档位的真实取舍",fontproperties=FONT,fontsize=11,loc="left")
    ax.grid(alpha=.6)
    ax.legend(prop=FontProperties(fname=FONT.get_file(),size=7.5), frameon=False, loc="lower right")
    ax=axes[1]
    labels=["原冻结头", "修复/损害头", "均值诊断", "新LoRA留出"]
    vals=[60.5309734513,62.6548672566,68.6725663717,57.3451327434]
    bars=ax.bar(range(4), vals, color=[GREY,GREY,TEAL,RED], width=.63)
    ax.set_xticks(range(4),labels,rotation=28,ha="right",fontproperties=FONT,fontsize=8)
    ax.set_ylim(45,76)
    ax.set_ylabel("收益排序正确率 (%)", fontproperties=FONT, fontsize=9)
    ax.set_title("更复杂训练未改善泛化",fontproperties=FONT,fontsize=11,loc="left")
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.8,f"{v:.2f}",ha="center",fontsize=8)
    ax.grid(axis="y",alpha=.55)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.88,wspace=.36)
    finish(fig,"latest_development.png")


if __name__ == "__main__":
    comparison()
    joint_surface()
    latest_development()
    print(json.dumps({"figure_directory":str(OUT),"figures":sorted(p.name for p in OUT.glob("*.png"))},ensure_ascii=False))
