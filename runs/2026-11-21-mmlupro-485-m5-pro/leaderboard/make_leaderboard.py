"""Build the VoC leaderboard (LEADERBOARD.md + LEADERBOARD.csv) from registered result files.

Every entry is one method evaluated on the same development panels (MMLU-Pro 477, TabMWP 623; seeds
103303/103307) against Original70, with generated-token saving and paired-bootstrap 95% CI.
Gate per panel: accuracy delta >= +0.10 pp AND generated saving >= 50%.
Ranking: methods passing on every panel first, then by worst-panel accuracy delta, then mean saving.

Development data only. The official gate is on independent questions; a row here is a candidate,
not a pass.

Usage: python3 make_leaderboard.py  (run from leaderboard/; paths in REGISTRY are relative to it)
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent  # runs/2026-11-21-mmlupro-485-m5-pro
PANELS = [("mmlupro477", "103303"), ("mmlupro477", "103307"), ("tabmwp623", "103303"), ("tabmwp623", "103307")]
GATE_PP, GATE_SAVE = 0.10, 50.0

# (method id, description, result file, key inside the file, hardware note)
POLICIES = {
    "v60_full": "v60 bounded cascade, cap 512 (64-token prefix, capped answer, candidate/repair, late option choice)",
    "fixed_a448": "v60 stream, stop at answer token 448 and read out the option",
    "fixed_a384": "v60 stream, stop at answer token 384 and read out the option",
    "fixed_a320": "v60 stream, stop at answer token 320 and read out the option",
    "signals": "VoC stop/continue/switch on the v60 stream, token signals, lambda fitted offline",
    "signals_online": "same, lambda controlled online per batch of 8",
    "archived": "same policy with read-out and position features only (no token signals)",
    "random_matched_to_signals": "uninformed random mix of the same actions at the same cost",
}
REGISTRY = [
    # file, label suffix, hardware, target
    ("../v60-signal/analysis/V60_SIGNAL_ANALYSIS.json", "", "v60: RTX 5090; Original70: RTX 5070 Ti", "saving target 55%"),
    ("../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.52.json", "@52", "v60: RTX 5090; Original70: RTX 5070 Ti", "saving target 52%"),
    ("../v60-signal/analysis/V60_SIGNAL_ANALYSIS_T0.505.json", "@50.5", "v60: RTX 5090; Original70: RTX 5070 Ti", "saving target 50.5%"),
    ("../v60-signal/analysis/V60_SIGNAL_ANALYSIS_O70_5090.json", "·same-hw", "both RTX 5090", "saving target 55%"),
]
TARGETED = {"signals", "signals_online", "archived", "random_matched_to_signals"}


def rows():
    seen = {}
    for rel, suffix, hw, target in REGISTRY:
        path = (HERE / rel).resolve()
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        for pol, desc in POLICIES.items():
            if suffix and pol not in TARGETED and "same-hw" not in suffix:
                continue  # untargeted policies are identical across saving targets
            cells = [d.get(p, {}).get(s, {}).get(pol) for p, s in PANELS]
            if not all(cells):
                continue
            name = pol + suffix
            note = desc + (f" ({target})" if pol in TARGETED else "")
            seen[name] = dict(method=name, description=note, hardware=hw, source=rel, cells=cells)
    # batch packages (same hardware, full development panels): BATCH*_SCORES.json "full" cells
    for rel in ("../voc-batch-1/analysis/BATCH1_SCORES.json", "../voc-batch-2/analysis/BATCH2_SCORES.json"):
        path = (HERE / rel).resolve()
        if not path.exists():
            continue
        full = json.loads(path.read_text()).get("full", {})
        for vid, cells_by in full.items():
            cells = [cells_by.get(f"{p}/{s}") for p, s in PANELS]
            if not all(cells) or vid == "p64_c512":
                continue  # p64_c512 is v60_full·same-hw already
            name = f"batch.{vid}·same-hw"
            seen[name] = dict(method=name, description=f"v60 cascade with native prefix {vid.split('_')[0][1:]} and answer cap {vid.split('_c')[1]} (batch package)",
                              hardware="both RTX 5090", source=rel, cells=cells)
    # external training-free baselines (ext-baselines-A): RTX 4090, each vs Original70 on the same RTX 4090
    for rel in ("../ext-baselines-a/analysis/EXT_A_SCORES.json", "../ext-baselines-a/analysis/EXT_A_SCORES_prelim2seeds.json"):
        path = (HERE / rel).resolve()
        if not path.exists():
            continue
        final = json.loads(path.read_text()).get("final", {})
        for key, f in final.items():
            gc = f.get("gate", {}).get("cells", {})
            cells = [gc.get(f"{p}/{s}") for p, s in PANELS]
            if not all(cells):
                continue
            cells = [dict(delta_pp=c["delta"], saving_pct=100 * c["save"], ci95=c.get("ci", [float("nan")] * 2)) for c in cells]
            name = f"ext.{f['family']}[{f['role']}]·4090"
            if name in seen:
                continue
            seen[name] = dict(method=name, description=f"external baseline {f['family']} ({f['config']}; {f['role'].replace('_', ' ')}), "
                              "replayed on native Qwen3 thinking (ext-baselines-A)", hardware="both RTX 4090", source=rel, cells=cells)
        break
    out = []
    for r in seen.values():
        c = r["cells"]
        passes = [x["delta_pp"] >= GATE_PP and x["saving_pct"] >= GATE_SAVE for x in c]
        r.update(passes=sum(passes), worst_pp=min(x["delta_pp"] for x in c),
                 mean_pp=sum(x["delta_pp"] for x in c) / len(c),
                 min_save=min(x["saving_pct"] for x in c), mean_save=sum(x["saving_pct"] for x in c) / len(c),
                 ci_clear=sum(x["ci95"][0] > 0 for x in c), all_pass=all(passes))
        out.append(r)
    out.sort(key=lambda r: (not r["all_pass"], r["min_save"] < GATE_SAVE, -r["worst_pp"], -r["mean_save"]))
    return out


def main():
    rs = rows()
    head = ["rank", "method", "gate panels", "worst Δpp", "mean Δpp", "min saving %", "CI>0 panels"] + \
           [f"{p}/{s}" for p, s in PANELS]
    md = ["# VoC leaderboard (development panels)", "",
          "Accuracy delta vs Original70 in percentage points and generated-token saving, per panel "
          "(MMLU-Pro 477 dev, TabMWP 623 author-train; seeds 103303/103307). Gate per panel: "
          f"Δ ≥ +{GATE_PP} pp and saving ≥ {GATE_SAVE:.0f}%. Development data only: a full row here is a "
          "candidate for independent validation, not a gate pass. Regenerate with `python3 make_leaderboard.py`.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    with open(HERE / "LEADERBOARD.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "method", "gate_panels", "worst_pp", "mean_pp", "min_saving", "mean_saving",
                    "ci_clear_panels", "hardware", "source"] +
                   [f"{p}_{s}_{k}" for p, s in PANELS for k in ("delta_pp", "ci_lo", "ci_hi", "saving")])
        for i, r in enumerate(rs, 1):
            cells = [f"{x['delta_pp']:+.2f} / {x['saving_pct']:.1f}%{' ✓' if x['delta_pp'] >= GATE_PP and x['saving_pct'] >= GATE_SAVE else ''}"
                     for x in r["cells"]]
            md.append(f"| {i} | `{r['method']}` | {r['passes']}/4 | {r['worst_pp']:+.2f} | {r['mean_pp']:+.2f} | "
                      f"{r['min_save']:.1f} | {r['ci_clear']}/4 | " + " | ".join(cells) + " |")
            w.writerow([i, r["method"], r["passes"], round(r["worst_pp"], 2), round(r["mean_pp"], 2),
                        round(r["min_save"], 2), round(r["mean_save"], 2), r["ci_clear"], r["hardware"], r["source"]] +
                       [v for x in r["cells"] for v in (x["delta_pp"], *x["ci95"], x["saving_pct"])])
    md += ["", "## Methods", ""]
    for r in rs:
        md.append(f"- `{r['method']}`: {r['description']}. Hardware: {r['hardware']}. Source: `{r['source']}`.")
    prev = (HERE / "LEADERBOARD.md").read_text() if (HERE / "LEADERBOARD.md").exists() else ""
    keep = prev[prev.index("\n## 实验矩阵"):] if "\n## 实验矩阵" in prev else ""  # hand-written sections survive
    (HERE / "LEADERBOARD.md").write_text("\n".join(md) + "\n" + keep)
    print("\n".join(md[:len(rs) + 6]))


if __name__ == "__main__":
    main()
