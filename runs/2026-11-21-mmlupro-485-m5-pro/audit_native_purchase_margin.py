"""Diagnose the frozen option-margin rule from all 94 paired training states."""
from pathlib import Path
import sys

from buy_native_answer import ROOT, SEEDS, bank
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    folder = root / ROOT / "range-training-mixed/original-pairs/stratified/capped-tail"
    policy = folder / "PURCHASE_FROZEN.json"
    name, price = read(policy)["policy"]["name"].split("/")
    assert name == "margin"
    cutoff = float(price)
    rows = bank(root)
    cases = {pair[0] for pair in read(folder / "FROZEN.json")["pairs"]}
    groups = {}
    for seed in SEEDS:
        sample = [r for r in rows if r["seed"] == seed]
        assert len(sample) == 47
        for r in sample:
            direct, paid, _ = r["outcomes"]
            r["gain"] = paid[0] - direct[0]
        groups[seed] = {}
        for label, block in (("bought", [r for r in sample if r["margin"] < cutoff]),
                             ("skipped", [r for r in sample if r["margin"] >= cutoff])):
            groups[seed][label] = dict(n=len(block), improved=sum(r["gain"] > 0 for r in block),
                harmed=sum(r["gain"] < 0 for r in block), net=sum(r["gain"] for r in block),
                matched_cases=sum(r["id"] in cases for r in block),
                extra_generated_if_bought=sum(r["outcomes"][1][1] - r["outcomes"][0][1] for r in block),
                extra_total_if_bought=sum(r["outcomes"][1][2] - r["outcomes"][0][2] for r in block))
        positive = [r for r in sample if r["gain"] > 0]
        other = [r for r in sample if r["gain"] <= 0]
        pairs = len(positive) * len(other)
        rank = sum((p["margin"] < q["margin"]) + 0.5 * (p["margin"] == q["margin"])
                   for p in positive for q in other)
        groups[seed]["positive_vs_other_pairs"] = pairs
        groups[seed]["lower_margin_auc_for_improvement"] = rank / pairs if pairs else None
    atomic(folder / "MARGIN_DIAGNOSTIC.json", dict(frozen=hash_file(policy), source=hash_file(folder / "AUDIT.json"),
        scope="47 training questions, both seeds, unweighted observed counts. Direct vs paid terminal generation conditional on the same prefix and paid option read. AUC compares improved vs other states, lower option gap ranks higher. These labels are diagnostic only.",
        by_seed=groups))
    print(groups)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
