"""Rebuild FRONTIER_TABLE.csv from the signal-acquisition frontier JSONs (dev cohorts, pp vs Original70)."""
import csv, json, pathlib
here = pathlib.Path(__file__).resolve().parent
a = here.parents[1] / "runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/analysis"
rows = []
for name in ["FRONTIER_CV.json", "FRONTIER_CV_TWOHEAD.json"]:
    for cohort, seeds in json.load(open(a / name)).items():
        for seed, levels in seeds.items():
            for level, pols in levels.items():
                for pol, v in pols.items():
                    if name.endswith("TWOHEAD.json") and pol != "twohead":
                        continue
                    rows.append([cohort, seed, level.replace("save>=", "").rstrip("%"), pol, "" if v is None else v])
with open(here / "FRONTIER_TABLE.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cohort", "seed", "min_saving_pct", "policy", "acc_delta_pp_vs_o70"]); w.writerows(rows)
print(len(rows), "rows")
