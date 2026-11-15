"""Post-audit cost tails, paired variability and explicitly approximate planning."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.external_controls import audit_external_root
from scripts.repeated_pilot_design import BANK
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl, write_json


def run(pilot, external, analysis, destination):
    import pyarrow.parquet as pq

    pilot, external, analysis, destination = map(Path, (pilot, external, analysis, destination))
    result = json.loads((analysis / "RESULTS.json").read_text())
    audit = json.loads((analysis / "pilot-audit/AUDIT.json").read_text())
    require(result["status"] == "complete_real_audited" and audit["status"] == "audited", "Audit first")
    require(not destination.exists(), "Preserve prior diagnostics")
    for name, expected in audit["source_sha256"].items():
        require(digest(pilot / name) == expected, "Changed audited pilot artifact")
    require(digest(pilot / "manifest.json") == result["pilot_sha256"] and
            digest(external / "manifest.json") == result["source_sha256"], "Changed audited run")
    external_manifest, external_lock, external_rows = audit_external_root(external)
    cfg = json.loads((BANK / "manifest.json").read_text())
    official = Path("outputs/pinned-gsm8k/train.parquet")
    require(digest(official) == cfg["official_train_sha256"], "Changed grading source")
    data = pq.read_table(official, columns=["question", "answer"]).to_pylist()
    rows = read_jsonl(pilot / "evaluation.jsonl")
    gold = {}
    for row in rows:
        original = data[int(row["id"].split(":")[-1])]
        require(original["question"] == row["question"], "Changed official question")
        gold[row["id"]] = original["answer"].rsplit("####", 1)[1].strip()
    values, selected, tails = {}, {}, {}
    seals = read_jsonl(pilot / "evaluation-seals.jsonl")
    names = {"voc":result["primary_choices"]["pilot"]["voc"],
             "internal_baseline":result["primary_choices"]["pilot"]["baseline"], "fixed384":"fixed/384"}
    for label, name in names.items():
        choices = [choice for seal in seals for choice in seal["decisions"]["choices"][name]]
        outcomes = [[repeat[choice] for repeat in row["rollouts"]] for row,choice in zip(rows, choices, strict=True)]
        selected[label] = [(a["full_generated_tokens"], a["final_finish"] == "length") for pair in outcomes for a in pair]
        values[label] = np.asarray([[[float(grade_answer(a["final_text"],gold[r["id"]],"numeric_v2").correct),
                                     a["full_generated_tokens"]] for a in pair] for r,pair in zip(rows,outcomes,strict=True)]).mean(1)
    deer = external_rows["evaluation"][external_lock["primary"]]
    selected["deer"] = [(r["cost"]["full_generated_tokens"],r["cost"]["final_truncated"]) for repeat in deer for r in repeat]
    values["deer"] = np.asarray([[[float(r["completed"] and grade_answer(r["final_text"],gold[r["id"]],"numeric_v2").correct),
                                   r["cost"]["full_generated_tokens"]] for r in repeat] for repeat in deer]).mean(0)
    for label, mean in result["primary_means"].items():
        require(np.allclose(values[label].mean(0),mean,atol=1e-12,rtol=0), "Supplement differs from primary report")
    for label, records in selected.items():
        costs = np.asarray([x[0] for x in records])
        tails[label] = dict(rollouts=len(costs),mean=float(costs.mean()),
                           quantiles=dict(zip(("p50","p90","p95","p99"),np.quantile(costs,[.5,.9,.95,.99]).tolist())),
                           maximum=int(costs.max()),final_cap_hits=sum(x[1] for x in records))
    bootstrap=np.random.default_rng(20261114).integers(0,len(rows),(2000,len(rows)))
    relative={}
    for label in ("internal_baseline","fixed384","deer"):
        a,b=values["voc"][:,1],values[label][:,1]
        relative[label]=dict(token_saving=float(1-a.mean()/b.mean()),
                            ci95=np.quantile(1-a[bootstrap].mean(1)/b[bootstrap].mean(1),[.025,.975]).tolist())
    difference=values["voc"]-values["deer"]
    variance=np.var(difference,axis=0,ddof=1)
    z=NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.8)
    planning=dict(accuracy_margin=.02,assumed_true_accuracy_difference=0.,assumed_token_saving=.05,
                  alpha_one_sided=.05,power=.8,question_cluster_variance=variance.tolist(),
                  normal_approx_accuracy_n=math.ceil(z*z*variance[0]/.02**2),
                  normal_approx_cost_n=math.ceil(z*z*variance[1]/(.05*values["deer"][:,1].mean())**2),
                  scope="Exploratory pilot-based normal approximation, not a frozen sample-size guarantee. Assumes unchanged variances, true equal accuracy and 5% cost saving; ignores model refitting, multiplicity and dataset/model shift.")
    times={}
    batches=read_jsonl(pilot/"batch-timings.jsonl")
    for role in ("train","validation","evaluation"):
        role_rows=read_jsonl(pilot/(role+".jsonl"));role_seals=read_jsonl(pilot/(role+"-seals.jsonl"))
        prefix=sum(r["prefix_batch_s"] for r in role_rows[::8])
        feature=sum(s["feature_timing"]["wall_seconds"] for s in role_seals)
        action=sum(b["wall_s"] for b in batches if b["role"]==role)
        times[role]=dict(questions=len(role_rows),prefix_s=prefix,features_s=feature,all_action_batches_s=action,
                        total_measured_acquisition_s=prefix+feature+action)
    external_times={role:sum(json.loads((external/relative/"manifest.json").read_text())["wall_s"]
                            for relative in external_manifest["run_manifests"] if relative.startswith(role+"/"))
                    for role in ("validation","evaluation")}
    report=dict(captured_utc=datetime.now(timezone.utc).isoformat(),status="descriptive_after_audit",
                cost_tail_scope="192 rollout costs per policy are descriptive; inferential unit remains 96 questions",
                cost_tails=tails,relative_token_savings=relative,prospective_sample_size_diagnostic=planning,
                internal_acquisition_timing=times,external_acquisition_seconds=external_times,
                timing_scope="Acquisition of all branches, including discarded trials; not deployed-policy latency",
                primary_results_sha256=digest(analysis/"RESULTS.json"),script_sha256=digest(__file__))
    write_json(destination,report)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("pilot","external","analysis","destination"):parser.add_argument("--"+name,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.pilot,args.external,args.analysis,args.destination),indent=2))
