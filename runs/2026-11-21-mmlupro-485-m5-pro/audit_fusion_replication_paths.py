"""Locate paired gains and losses by the frozen candidate's actual execution path."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
import portable_voc


def path_name(row):
    if row.get("fusion") is not None:
        return "native_readout_with_short" if row["fusion"]["short"] is not None else "native_readout_alone"
    return row["executed_path"]


def run(folder):
    manifest_file = folder / "manifest.json"
    report_file = folder / "RECONCILED.json"
    manifest = read(manifest_file)
    report = read(report_file)
    assert manifest["status"]=="complete" and report["complete"] and not report["independent"]
    assert report["manifest_sha256"]==portable_voc.hash_file(manifest_file)
    assert report["receipts"]==manifest["receipts"] and report["device"]==manifest["binding"]["device"]
    counts = defaultdict(lambda:defaultdict(Counter))
    replacement = defaultdict(Counter)
    for name, digest in manifest["receipts"].items():
        block = checked_receipt(folder/"batches"/name, digest)
        rows = [block["arms"][k]["rows"] for k in ("original70","native432","fusion112")]
        baseline = block["arms"]["original70"]
        assert sum(row["full_generated_tokens"] for row in baseline["rows"])==baseline["generated"]
        assert sum(row["input_tokens_submitted"] for row in baseline["rows"])==baseline["submitted"]
        expense = block["arms"]["fusion112"]["policy_paths"].get("blind_112", {})
        swap = replacement[str(block["seed"])]
        swap.update(generated=-expense.get("generated",0),submitted=-expense.get("submitted",0))
        for qid, orig, native, fusion in zip(block["ids"],*rows,strict=True):
            assert orig["problem_id"]==native["id"]==fusion["id"]==qid
            assert orig["seed"]==native["seed"]==fusion["seed"]==block["seed"]
            before, raw, after = (int(row["correct"]) for row in (orig,native,fusion))
            if fusion["executed_path"]=="blind_112":
                swap.update(generated=orig["full_generated_tokens"], submitted=orig["input_tokens_submitted"],
                            net_correct=before-after, n=1)
            tally = counts[str(block["seed"])][path_name(fusion)]
            tally.update(n=1, original_correct=before, native_correct=raw, candidate_correct=after,
                         fixes=int(after>before), losses=int(after<before), delta=after-before,
                         rank_and_short_gain=after-raw, both_wrong=int(not before and not after))
    for seed, subgroups in counts.items():
        totals = sum((values for values in subgroups.values()),Counter())
        arms = report["by_seed"][seed]["arms"]
        assert totals["n"]==arms["fusion112"]["n"]
        for source,field in (("original70","original_correct"),("native432","native_correct"),("fusion112","candidate_correct")):
            assert totals[field]==arms[source]["correct"]
        assert totals["fixes"]==report["by_seed"][seed]["paired_transitions"].get("01",0)
        assert totals["losses"]==report["by_seed"][seed]["paired_transitions"].get("10",0)
        swap=replacement[seed]
        ref, candidate=arms["original70"],arms["fusion112"]
        swap["replayed_correct"]=candidate["correct"]+swap["net_correct"]
        swap["replayed_generated"]=candidate["generated"]+swap["generated"]
        swap["generated_saving_pct"]=100*(1-swap["replayed_generated"]/ref["generated"])
        swap["replayed_total"]=swap["replayed_generated"]+candidate["submitted"]+swap["submitted"]
        swap["total_saving_pct"]=100*(1-swap["replayed_total"]/(ref["generated"]+ref["submitted"]))
    atomic(folder/"ROUTE_DIAGNOSIS.json",dict(device=report["device"],independent=False,by_seed=counts,
        original70_for_blind_112_replay=replacement,
        replay_scope="Substitute archived same-question Original70 rows for every entry blind_112 assignment, before decoding. A new subset batch can change sampled results; wall time for this mixture is unmeasured.",

        scope="Descriptive decomposition by the candidate's realized path. Compare with Original70 on the same questions and seed. Paths are selected and differ in question difficulty.",
        reconciled_sha256=portable_voc.hash_file(report_file),runner_sha256=portable_voc.hash_file(Path(__file__))))
    for seed, paths in counts.items():
        print(seed,[(name,row["n"],row["delta"],row["rank_and_short_gain"]) for name,row in paths.items()])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
