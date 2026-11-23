"""Grade blinded holdout receipts locally and reconcile both seeds per source."""

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from mmlupro_fresh_confirmation_audit import checked_batches, checked_receipt
from mmlupro_fusion_holdout_protocol import prompts
from mmlupro_prompt_batch_independent_report import interval
from mmlupro_v60_submitted_audit import read
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
import portable_voc


def grade_receipt(receipt, subjects):
    result = deepcopy(receipt)
    for arm, data in result["arms"].items():
        for row in data["rows"]:
            problem = subjects[row.get("problem_id", row.get("id"))]
            if arm == "original70":
                prediction = (row["raw"].get("answer") or {}).get("text","")
            elif arm == "candidate":
                prediction = row["answer"]
            else:
                raise ValueError(f"Unexpected arm: {arm}")
            row["correct"] = int(grade_answer(prediction,problem.answer,problem.grader).correct)
        if arm == "candidate" and any("executed_path" in row for row in data["rows"]):
            names = {row["executed_path"]:row["entry_action"] for row in data["rows"]}
            assert set(names) == set(data["policy_paths"]) and len(set(names.values())) == len(names)
            data["policy_paths"] = {names[path]:cost for path,cost in data["policy_paths"].items()}
    return result


def reconcile(source, rows, directory, hashes, digest, regrade):
    definition = dict(source, batches_per_seed=len(source["schedule"]))
    subjects = {row["id"]:Problem(row["id"],row["question"],row["answer"],row["grader"]) for row in rows}
    stats = defaultdict(list)
    expected = {f'{group["batch"]:03d}-{seed}.json' for group in definition["schedule"] for seed in source["seeds"]}
    assert expected == set(hashes) == {path.name for path in directory.glob("*.json")}
    with TemporaryDirectory(prefix="voc-local-regrade-") as temp:
        staged = Path(temp)
        rebuilt = {}
        for group in definition["schedule"]:
            paired = []
            for seed in definition["seeds"]:
                name = f'{group["batch"]:03d}-{seed}.json'
                raw = checked_receipt(directory/name,hashes[name])
                audited = grade_receipt(raw,subjects)
                stats_arms = []
                for arm in ("original70","candidate"):
                    data = audited["arms"][arm]
                    generated, submitted = data["generated"],data["submitted"]
                    stats_arms.append([len(data["rows"]),sum(row["correct"] for row in data["rows"]),
                                       generated,submitted,generated+submitted,data["seconds"]])
                paired.append(stats_arms)
                path = staged/name
                path.write_text(json.dumps(audited,allow_nan=False)+"\n")
                rebuilt[name] = portable_voc.hash_file(path)
            stats[group["stratum"]].append(paired)
        result = checked_batches(definition,rows,staged,rebuilt,digest,regrade)
    bounds = interval(stats.values())
    for i, seed in enumerate(definition["seeds"]):
        result["by_seed"][seed]["joint_paired95"] = bounds[i]
    return dict(result, raw_receipt_sha256=hashes)


def run(root, protocol_dir, output):
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    protocol_file = protocol_dir/"PROTOCOL.json"
    protocol = read(protocol_file)
    release_file = protocol_dir/"RELEASE.json"
    release = read(release_file)
    assert release["protocol_sha256"] == portable_voc.hash_file(protocol_file)
    manifest = read(output/"manifest.json")
    assert (manifest["status"],manifest["states"],manifest["target"],manifest["errors"]) == (
        "complete",protocol["total_states"],protocol["total_states"],0)
    seal = portable_voc.hash_file(release_file)
    assert manifest["binding"]["registration"] == seal and manifest["binding"]["device"] == "cuda"
    assert (manifest["binding"]["model"],manifest["binding"]["q"],manifest["binding"]["worker"]) == (
        protocol["model"],protocol["q"],release["worker_sha256"])
    assert set(manifest["receipts"]) == set(protocol["panels"])
    results = {}
    for name, panel in protocol["panels"].items():
        source = (root/panel["roster"]).resolve()
        assert source.is_relative_to(root) and portable_voc.hash_file(source) == panel["roster_sha256"]
        projection = protocol_dir/panel["file"]
        assert portable_voc.hash_file(projection) == panel["prompts_sha256"]
        assert prompts(source) == list(map(json.loads,projection.read_text().splitlines()))
        records = list(map(json.loads,source.read_text().splitlines()))
        results[name] = reconcile(dict(panel,seeds=protocol["seeds"]),records,output/"batches"/name,
                                  manifest["receipts"][name],seal,parent.regrade)
    count = sum(row["regraded_outputs"] for row in results.values())
    assert count == protocol["total_outputs"]
    audit = dict(registration=seal,physical_device=manifest["binding"]["device"],
                 regraded_outputs=count,panels=results,paired_gate_all_sources=all(
                    row["pass_both_seeds"] for row in results.values()),independent=True,
                 scope="Regrade on the locally held author labels after sealed CUDA acquisition. Report "
                       "registered point thresholds for each dataset and seed, plus descriptive uncertainty.")
    atomic(output/"INDEPENDENT_VERIFIED.json",audit)
    print(json.dumps(dict(regraded_outputs=count,paired_gate_all_sources=audit["paired_gate_all_sources"])))


if __name__ == "__main__":
    run(*(Path(value).resolve() for value in sys.argv[1:]))
