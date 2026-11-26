"""Check physically measured blind restarts and fully costed held-batch routing."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import prefix_features
from mathbench_transfer_fit import features
from mmlupro_blind_restart import CAPS
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_factorized_routing import compare as compare_risk_models
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_short_confidence_audit import confidence_features
from mmlupro_two_stage_correction import text_evidence
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


MIN_MARGIN=.40
POLICIES=("direct", "readout", "guarded_readout")


def price(profile,base,mode):
    hit=base[0]
    generated=profile["generated"]
    submitted=profile["submitted"]
    if profile["direct_choice"]:
        hit=profile["correct"]
    elif mode!="direct":
        # The readout and its emitted option are paid even if rejected afterward.
        r=profile["readout"]
        generated+=r["generated"]
        submitted+=r["submitted"]
        if mode=="readout" or r["margin"]>=MIN_MARGIN:
            hit=r["correct"]
    return (hit,base[1]+generated,base[2]+submitted)


def load_panel(root, checkpoint_rows=None, cap_design=None):
    folders=[root/name for name in (
        "mmlupro-477-route-confirmation", "mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development", "mmlupro-bounded-correction-development",
        "mmlupro-short-confidence-development", "mmlupro-blind-restart-development")]
    paths=[p/file for p,file in zip(folders,("AUDIT.json","AUDIT.json","ACQUISITION.json","AUDIT.json",
        "ACQUISITION.json","ACQUISITION.json"),strict=True)]
    a,b,c,d,e,f=map(read,paths)
    state=read(folders[-1]/"manifest.json")
    assert (state["states"],state["target"],state["status"],state["errors"])==(954,954,"complete",0)
    assert f["registration"]["runner"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_blind_restart.py"))
    assert f["registration"]["source"]==portable_voc.hash_file(paths[1])
    audit_files=(a["verified_batches"],b["batch_hashes"],c["batches"],d["batches"],e["batches"],f["batches"])
    cohort={row["id"]:row for row in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    costs=audit_v60(root)
    outcome=defaultdict(list)
    available=defaultdict(list)
    diagnostic=defaultdict(lambda: defaultdict(Counter))
    motion=defaultdict(Counter)
    overlap=defaultdict(Counter)
    folds,seeds,design,baseline=[],[],[],[]
    seen={}
    names=tuple(f"{mode}_{cap}" for cap in CAPS for mode in POLICIES)
    for name in sorted(f["batches"]):
        batch_paths=[p/"batches"/name for p in folders]
        assert [portable_voc.hash_file(p) for p in batch_paths]==[x[name] for x in audit_files]
        reference,fast,resume,bounded,telemetry,blind=map(read,batch_paths)
        ids,seed=fast["ids"],fast["seed"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (reference,resume,bounded,telemetry,blind))
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        motion[seed].update(blind["timing"])
        for i,(qid,old,row) in enumerate(zip(ids,reference["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(old["problem_id"],old["seed"])==(row["id"],row["seed"])
            assert (qid,seed) not in seen and seen.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            seen[qid,seed]=fold
            folds.append(fold)
            seeds.append(seed)
            baseline.append((old["correct"],old["output_tokens"],old["output_tokens"]+old["input_tokens_submitted"]))
            cap=resume["arms"]["resume"][0][i]
            base=incumbent(row,cap,costs[name][i])
            outcome["capped_resume"].append(base)
            available["capped_resume"].append(True)
            offered=options(cohort[qid]["question"])
            values=[float(numeric_value(v)) for v in offered]
            answered=proposal(row["accepted"],offered)
            draft=row["answer"]["text"] if row["answer"] else ""
            extracted=proposal(draft,offered)
            late=row.get("late_readout") or {}
            question=features(cohort[qid])
            draft_stats=draft_features(row,values)
            confidence=confidence_features(telemetry["scores"][qid])
            design.append(np.r_[question,draft_stats,prefix_features(row,values),confidence,text_evidence(draft,answered),
                bool(late),late.get("margin",0.),answered is not None,extracted is not None,extracted==answered])
            if cap_design is not None:
                # Skipping continuation invokes the original v60 recovery. Neither
                # its answer nor its costs are visible when that decision is made.
                outcome["skip_resume_at_cap"].append(incumbent(row,None,costs[name][i]))
                available["skip_resume_at_cap"].append(cap is not None)
                cap_design.append(np.r_[question,draft_stats,confidence,text_evidence(draft,extracted)])
            measurement=blind["rows"][i]
            assert cap is None or measurement is None
            if checkpoint_rows is not None:
                checkpoint_rows.append(measurement)
            improves=[]
            for limit in CAPS:
                for mode in POLICIES:
                    strategy=f"{mode}_{limit}"
                    row_cost=base
                    if measurement is not None:
                        profile=measurement["profiles"][str(limit)]
                        row_cost=price(profile,base,mode)
                        t=diagnostic[seed][strategy]
                        t.update(attempts=1,direct_box=int(profile["direct_choice"] is not None),
                                 readout_used=int(mode!="direct" and profile["direct_choice"] is None),
                                 gains=int(row_cost[0]>base[0]),losses=int(row_cost[0]<base[0]),
                                 generated=row_cost[1]-base[1],submitted=row_cost[2]-base[2])
                    outcome[strategy].append(row_cost)
                    available[strategy].append(measurement is not None)
                    improves.append(row_cost[0]>base[0])
            old_improves=[]
            for arm in ARMS:
                result=bounded["arms"][arm][0][i] if cap is None else None
                comparison=(result["correct"],base[1]+result["generated"],base[2]+result["submitted"]) if result else base
                outcome[arm].append(comparison)
                available[arm].append(result is not None)
                old_improves.append(comparison[0]>base[0])
            overlap[seed][str((any(improves),any(old_improves)))]+=1
    assert len(seen)==954 and set(folds)==set(range(5))
    return (folders,paths,f,outcome,available,diagnostic,motion,overlap,folds,seeds,design,baseline)


def run(root):
    (folders,paths,f,outcome,available,diagnostic,motion,overlap,folds,seeds,design,baseline)=load_panel(root)
    names=tuple(f"{mode}_{cap}" for cap in CAPS for mode in POLICIES)
    reports={}
    for method,arms in (("blind_only",names),("old_only",ARMS),("all",(*ARMS,*names))):
        labels=("capped_resume",*arms)
        ledger=np.array([outcome[k] for k in labels]).transpose(2,1,0)
        possible=np.column_stack([available[k] for k in labels])
        reports[method]=stage_replay(labels,{"before_attempt":np.asarray(design)},*ledger,possible,
                                     np.asarray(baseline),np.asarray(folds),np.asarray(seeds))
        if method=="all":
            conditional=compare_risk_models(labels,np.asarray(design),*ledger,possible,
                                            np.asarray(baseline),np.asarray(folds),np.asarray(seeds))
    record=dict(states=len(folds),batches=len(f["batches"]),registration=f["registration"],
        source_digests={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths},
        runner_sha256=portable_voc.hash_file(Path(__file__)),component_seconds=motion,full_coverage_branches=diagnostic,
        gain_overlap=overlap,results=reports,risk_estimator_comparison=conditional,
        scope="Full independent numeric draft physically decoded up to 224 tokens without prior or options. The 112-token "
        "branch truncates the same greedy trace and pays its own physically measured option readout when configured. "
        "Rejection pays all incurred cost. Wall times describe the measured 224-token decode and separate readouts, "
        "not a deployed mixed policy. Confidence features reuse original decode probabilities. Development only.")
    out=folders[-1]/"AUDIT.json"
    temporary=out.with_suffix(".next")
    temporary.write_text(json.dumps(record,indent=2)+"\n")
    temporary.replace(out)
    print("Verified",len(folds),"states and",len(f["batches"]),"batches.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
