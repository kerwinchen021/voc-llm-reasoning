"""Attribute completed independent differences to the elementary entry paths."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from mmlupro_fresh_confirmation_audit import checked_receipt, read
import portable_voc


def record_pair(counter, reference, candidate):
    old, new = int(reference["correct"]), int(candidate["correct"])
    counter.update(n=1, reference_correct=old, candidate_correct=new, corrected=int(new > old),
                   regressed=int(new < old), original_generated=reference["output_tokens"],
                   original_submitted=reference["input_tokens_submitted"])


def explain(output):
    header = read(output / "manifest.json")
    assert (header["status"], header["states"], header["errors"]) == ("complete", header["target"], 0)
    registration = output / "REGISTRATION.json"
    pointer = portable_voc.hash_file(registration)
    acquisition = output / "ACQUISITION.json"
    verified_path = output / "INDEPENDENT_VERIFIED.json"
    verified, acquired = read(verified_path), read(acquisition)
    assert pointer == header["registration"] == acquired["registration"] == verified["registration"]
    assert verified["acquisition_sha256"] == portable_voc.hash_file(acquisition)
    assert acquired["batches"] == header["batches"]
    plan = read(output / "PANEL_PLAN.json")
    results = {}
    for name, control in plan["panels"].items():
        questions = list(map(json.loads, (output / control["cohort"]).read_text().splitlines()))
        routes, strata = {}, {}
        for seed in plan["seeds"]:
            route_counts, groups = defaultdict(Counter), defaultdict(Counter)
            lost_original_cost = []
            for batch in control["schedule"]:
                filename = f'{batch["batch"]:03d}-{seed}.json'
                signature = acquired["batches"][name][filename]
                receipt = checked_receipt(output / "batches" / name / filename, signature)
                entries = [questions[pos] for pos in batch["offsets"]]
                assert receipt["registration"] == pointer and receipt["seed"] == seed
                assert receipt["ids"] == [row["id"] for row in entries]
                old, new = (receipt["arms"][label] for label in plan["arms"])
                paths = new["policy_paths"]
                counts = Counter(r["entry_action"] for r in new["rows"])
                assert set(paths) == set(counts)
                assert all(new[f] == sum(group[f] for group in paths.values())
                           for f in ("generated", "submitted", "decode_requests"))
                for action, part in paths.items():
                    route_counts[action].update(candidate_generated=part["generated"],
                        candidate_submitted=part["submitted"], candidate_subpath_seconds=part["seconds"])
                for question, a, b in zip(entries, old["rows"], new["rows"], strict=True):
                    assert question["id"] == a["problem_id"] == b["id"]
                    route = b["entry_action"]
                    group = question.get("representation", question["category"])
                    record_pair(route_counts[route], a, b)
                    record_pair(groups[group], a, b)
                    if a["correct"] and not b["correct"]:
                        lost_original_cost.append(a["output_tokens"])
            seed_key = str(seed)
            reference = verified["panels"][name]["by_seed"][seed_key]
            original, candidate = [reference["arms"][label] for label in plan["arms"]]
            assert len(questions) == control["questions"] == original["n"] == candidate["n"]
            assert sum(row["candidate_correct"] for row in route_counts.values()) == candidate["correct"]
            assert sum(row["reference_correct"] for row in route_counts.values()) == original["correct"]
            assert sum(row["original_generated"] for row in route_counts.values()) == original["generated"]
            assert sum(row["candidate_generated"] for row in route_counts.values()) == candidate["generated"]
            assert sum(row["original_submitted"] for row in route_counts.values()) == original["submitted"]
            assert sum(row["candidate_submitted"] for row in route_counts.values()) == candidate["submitted"]
            assert len(lost_original_cost) == sum(v["regressed"] for v in route_counts.values())
            needed = max(0, (len(questions) + 999) // 1000 - (candidate["correct"] - original["correct"]))
            slack = original["generated"] // 2 - candidate["generated"]
            minimum = (sum(sorted(lost_original_cost)[:needed]) if needed <= len(lost_original_cost) else None)
            routes[seed_key] = dict(
                by_entry_action=route_counts, remaining_generated_at_50_pct=slack,
                more_correct_for_gate=needed, cheapest_hindsight_original70_retry_for_needed=minimum,
                hindsight_budget_feasible=minimum is not None and minimum <= slack)
            strata[seed_key] = groups
        results[name] = dict(role=control["role"], by_seed=routes, by_stratum_and_seed=strata)
    audit = dict(registration=pointer, verified_sha256=portable_voc.hash_file(verified_path), panels=results,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Post-evaluation attribution on the now observed model evaluation. Retry cost floor "
              "uses the cheapest original-correct candidate-wrong rows with answers known. It "
              "assumes paying for both candidate and Original70 on those rows. This is an oracle "
              "budget diagnostic, not a learned policy or an independent result for a later candidate.")
    file = output / "POST_EVALUATION_PATHS.json"
    temp = file.with_suffix(".next")
    temp.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    temp.replace(file)
    return results


if __name__ == "__main__":
    panels = explain(Path(sys.argv[1]))
    for name, report in panels.items():
        print(name)
        for seed, row in report["by_seed"].items():
            print(seed, {k: v for k,v in row.items() if k != "by_entry_action"},
                  {a: (v["corrected"], v["regressed"]) for a,v in row["by_entry_action"].items()})
