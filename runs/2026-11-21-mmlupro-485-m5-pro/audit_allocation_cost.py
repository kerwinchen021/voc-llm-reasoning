"""Check registered batch hashes and score source-only conditional cost forecasts on all four panels."""
from pathlib import Path
import sys

import numpy as np
from buy_native_answer import ROOT,SEEDS
from fit_allocation_source_q import ACTIONS
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    split=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail/budget-split"
    fit=split/"source-q";live=fit/"live"
    source47=read(split/"AUDIT.json")["matrix"]
    source96=read(split/"mmlu-author-training/AUDIT.json")["rows"]
    forecasts={}
    for seed in map(str,SEEDS):
        forecasts[seed]=[np.mean([np.mean([q[seed][a][1:] for q in bank.values()],axis=0)
                                  for bank in (source47,source96)],axis=0).tolist() for a in ACTIONS]
    actual=read(live/"VERIFIED.json")
    for name,h in actual["receipts"].items():assert hash_file(live/name)==h
    reports={}
    for panel,ss in actual["by_panel"].items():
        reports[panel]={}
        for seed,d in ss.items():
            rows=d["rows"]
            pred=np.array([forecasts[seed][int(r["long"])] for r in rows])
            costs=np.array([r["candidate"][1:] for r in rows])
            reports[panel][seed]=dict(wape_pct=(100*np.abs(pred-costs).sum(axis=0)/costs.sum(axis=0)).tolist(),
                prefix_matches=sum(r["prefix_match"] for r in rows),n=len(rows))
    atomic(live/"COST.json",dict(source=hash_file(live/"VERIFIED.json"),forecasts_by_seed_and_action=forecasts,by_panel=reports,
        scope="Generated and submitted-plus-generated WAPE. Absolute cost forecast for each action and seed averages the two training populations equally. No development observations enter cost forecasts."))
    print(reports)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
