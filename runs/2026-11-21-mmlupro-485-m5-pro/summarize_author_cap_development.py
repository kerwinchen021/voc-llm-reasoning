"""Compare accuracy and measured costs for the completed three-arm development run."""

from collections import Counter
import json
from math import isclose
from pathlib import Path
import sys

from mmlupro_author_cap_development import ARMS, NAME
from mmlupro_fresh_confirmation_audit import checked_receipt, read
from mmlupro_prompt_batch_independent_report import METRICS, interval
import portable_voc


def report(root):
    folder = root / NAME
    manifest = read(folder / "manifest.json")
    assert (manifest["status"], manifest["states"], manifest["errors"]) == ("complete", manifest["target"], 0)
    underlying = folder / "AUDIT.json"
    audit = read(underlying)
    binding = manifest["binding"]
    assert audit["binding"] == binding and audit["batches"] == manifest["receipts"]
    assert audit["independent"] is False and tuple(binding["arms"]) == ARMS
    roster = folder / "cohort.jsonl"
    assert portable_voc.hash_file(roster) == binding["roster_sha256"]
    ids = [row["id"] for row in map(json.loads, roster.read_text().splitlines())]
    seeds, size = binding["seeds"], binding["batch_size"]
    assert len(seeds) == 2 and len(ids) * len(seeds) == manifest["target"]
    records = []
    raw_changes = {seed: Counter() for seed in seeds}
    for offset in range(0, len(ids), size):
        matched = []
        group = offset // size
        for index, seed in enumerate(seeds):
            name = f"{group:03d}-{seed}.json"
            data = checked_receipt(folder / "batches" / name, audit["batches"][name])
            at = group % len(ARMS)
            order = list(ARMS[at:] + ARMS[:at])
            if index % 2:
                order.reverse()
            assert data["order"] == order and list(data["arms"]) == order
            assert (data["ids"], data["seed"], data["registration"]) == (ids[offset:offset+size], seed, binding)
            entry = []
            for arm in ARMS:
                body = data["arms"][arm]
                generated, submitted = body["generated"], body["submitted"]
                entry.append((size, sum(row["correct"] for row in body["rows"]), generated,
                              submitted, generated + submitted, body["seconds"]))
            matched.append(entry)
            for old, short in zip(data["arms"]["frozen"]["rows"], data["arms"]["native432"]["rows"], strict=True):
                assert (old["id"], old["entry_action"]) == (short["id"], short["entry_action"])
                if short["executed_path"] == "native_replacement_432":
                    raw = short.get("raw_readout")
                    kind = "readout" if raw is not None else "natural"
                    regression = old["correct"] > short["correct"]
                    raw_changes[seed].update({kind: 1, kind + "_regressions": int(regression),
                                              "low_margin_regressions": int(regression and raw is not None
                                                                            and raw["margin"] < .2)})
        records.append(matched)
    assert len(records)*len(seeds) == len(audit["batches"])
    stats = {}
    for i, seed in enumerate(seeds):
        arms = audit["by_seed"][str(seed)]
        stats[seed] = {}
        for j, arm in enumerate(ARMS):
            observed = [sum(group[i][j][k] for group in records) for k in range(6)]
            expected = dict(**arms[arm], total=arms[arm]["generated"]+arms[arm]["submitted"])
            assert all(isclose(value, expected[key], rel_tol=1e-12, abs_tol=1e-12)
                       for key, value in zip(("n", *METRICS), observed, strict=True))
            stats[seed][arm] = expected
    comparisons = {}
    for first, second in (("original70", "frozen"), ("original70", "native432"), ("frozen", "native432")):
        columns = [ARMS.index(first), ARMS.index(second)]
        paired = [[[seed[arm] for arm in columns] for seed in group] for group in records]
        intervals = interval([paired])
        result = {}
        for i, seed in enumerate(seeds):
            a, b = (stats[seed][arm] for arm in (first, second))
            delta = b["correct"] - a["correct"]
            result[seed] = dict(delta_pp=100*delta/a["n"], correct_delta=delta,
                **{key+"_saving_pct":100*(1-b[key]/a[key]) for key in METRICS[1:]},
                passes=delta*1000 >= a["n"] and 2*b["generated"] <= a["generated"], paired95=intervals[i])
        comparisons[f"{first}_vs_{second}"] = result
    detail = dict(development_sha256=portable_voc.hash_file(underlying),
                  runner_sha256=portable_voc.hash_file(Path(__file__)), by_seed=stats, comparisons=comparisons,
                  charged_readout_regressions=raw_changes,
                  scope="Development only. End-to-end physical costs by arm and seed. Resample whole question "
                        "batches together across arms and seeds. Historical independent score stays separate.")
    path = folder / "COST_AND_ACCURACY.json"
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(detail, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
    for name, groups in comparisons.items():
        print(name, {seed: {k: row[k] for k in ("correct_delta", "generated_saving_pct", "total_saving_pct",
                                               "seconds_saving_pct", "passes")} for seed, row in groups.items()})


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
