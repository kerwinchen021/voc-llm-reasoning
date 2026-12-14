"""V60_FRONTIER.csv: v60 full and fixed answer checkpoints (plus policies) from V60_SIGNAL_ANALYSIS.json."""
import csv, json, pathlib
here = pathlib.Path(__file__).resolve().parent
d = json.load(open(here / "V60_SIGNAL_ANALYSIS.json"))
with open(here / "V60_FRONTIER.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["panel", "seed", "policy", "saving_pct", "delta_pp", "ci_lo", "ci_hi", "n"])
    for panel, seeds in d.items():
        for seed, pols in seeds.items():
            for pol, r in sorted(pols.items(), key=lambda kv: -kv[1]["saving_pct"] if isinstance(kv[1], dict) else 0):
                if isinstance(r, dict):
                    w.writerow([panel, seed, pol, r["saving_pct"], r["delta_pp"], *r["ci95"], r["n"]])
print("ok")
