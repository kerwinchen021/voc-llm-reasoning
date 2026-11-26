"""Regrade and reconcile a completed matched evaluation on the sealed fresh panels."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from mmlupro_cap512_confirmation import summarize
from mmlupro_cap512_confirmation_audit import check_arm, read
from mmlupro_fresh_panel_preflight import ARMS, PANELS
from mmlupro_route_confirmation import BATCH, SEEDS
import portable_voc
from voc_baseline.data import Problem


def checked_receipt(path, expected_sha256):
    assert portable_voc.hash_file(path)==expected_sha256
    return read(path)


def checked_batches(panel, rows, directory, hashes, registration, regrade):
    """Check source-specific batch identity, arm order, scores and measured cost."""
    subjects = {row["id"]:Problem(row["id"],row["question"],row["answer"],row["grader"]) for row in rows}
    assert len(rows)==len(subjects)==panel["questions"]
    assert len(panel["schedule"])==panel["batches_per_seed"]
    assert sorted(i for group in panel["schedule"] for i in group["offsets"])==list(range(len(rows)))
    tallies,by_stratum = [],defaultdict(list)
    outcomes,actions,raw = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    entry_actions = defaultdict(Counter)
    seen = set()
    for i,group in enumerate(panel["schedule"]):
        kind,offsets = group["stratum"],group["offsets"]
        assert group["batch"]==i and 0<len(offsets)<=BATCH
        assert all(rows[k].get("representation","scalar")==kind for k in offsets)
        ids = [rows[k]["id"] for k in offsets]
        paired = []
        for seed in SEEDS:
            name = f"{i:03d}-{seed}.json"
            data = checked_receipt(directory/name,hashes[name])
            assert (data["registration"],data["ids"],data["seed"],data["order"])==(
                registration,ids,seed,group["order_by_seed"][str(seed)])
            assert set(data["arms"])==set(ARMS) and name not in seen
            seen.add(name)
            stats,grades = [],[]
            for arm in ARMS:
                hit,cost,used,raw_cost = check_arm(data["arms"][arm],ids,seed,arm,subjects,regrade)
                stats.append([len(ids),sum(hit),cost["generated"],cost["submitted"],cost["seconds"]])
                grades.append(hit)
                actions[seed].update(used)
                raw[seed].update(raw_cost)
                if arm=="candidate" and "policy_paths" in data["arms"][arm]:
                    received = data["arms"][arm]
                    paths = Counter(row["entry_action"] for row in received["rows"])
                    assert set(paths)==set(received["policy_paths"])
                    for field in ("generated","submitted","decode_requests"):
                        assert received[field]==sum(part[field] for part in received["policy_paths"].values())
                    entry_actions[seed].update(paths)
            for before,after in zip(*grades,strict=True):
                outcomes[seed].update({f"{int(before)}{int(after)}":1})
            paired.append(stats)
        tallies.append(paired)
        by_stratum[kind].append(paired)
    assert seen==set(hashes)=={path.name for path in directory.glob("*.json")}
    assert len(seen)==panel["paired_batches"]
    report = summarize(tallies)
    for seed,stats in report.items():
        before,after = (stats["arms"][arm] for arm in ARMS)
        assert sum(outcomes[seed].values())==before["n"]==after["n"]==len(rows)
        gain = outcomes[seed]["01"]-outcomes[seed]["10"]
        assert gain==after["correct"]-before["correct"]
        assert stats["passes"]==(gain*1000>=len(rows) and after["generated"]*2<=before["generated"])
        stats["paired_outcomes"] = outcomes[seed]
        stats["candidate_actions"] = actions[seed]
        stats["raw_readout_cost"] = raw[seed]
        if entry_actions[seed]:
            assert sum(entry_actions[seed].values())==len(rows)
            stats["candidate_entry_actions"] = entry_actions[seed]
    return dict(questions=len(rows),checked_batches=len(seen),regraded_outputs=len(rows)*len(SEEDS)*len(ARMS),
                pass_both_seeds=all(v["passes"] for v in report.values()),by_seed=report,
                strata={kind:summarize(groups) for kind,groups in by_stratum.items()})


def audit(output):
    status = read(output/"manifest.json")
    if status["status"]!="complete" or status["errors"] or status["states"]!=status["target"]:
        raise RuntimeError("Independent run is incomplete. No outcome files were opened.")
    receipt = output/"ACQUISITION.json"
    acquisition = read(receipt)
    registration_path = output/"REGISTRATION.json"
    registration = portable_voc.hash_file(registration_path)
    plan = read(registration_path)
    assert acquisition["registration"]==status["registration"]==registration
    assert (plan["model"],plan["q"])==(portable_voc.MODEL_SHA,portable_voc.Q_SHA)
    artifacts = plan["artifacts"]
    assert artifacts["PANEL_PLAN.json"]==plan["panel_plan_sha256"]
    assert all(plan["candidate"][key] in artifacts for key in ("weights","runtime","development_audit"))
    for name,digest in artifacts.items():
        assert portable_voc.hash_file(output/name)==digest
    schedule = checked_receipt(output/"PANEL_PLAN.json",plan["panel_plan_sha256"])
    assert (schedule["seeds"],schedule["arms"],schedule["batch_size"])==(list(SEEDS),list(ARMS),BATCH)
    assert (schedule["accuracy_delta_min_pp"],schedule["generated_saving_min_pct"])==(.10,50)
    assert set(schedule["panels"])=={name for name,*_ in PANELS}
    assert set(acquisition["batches"])==set(schedule["panels"])
    assert sum(p["states"] for p in schedule["panels"].values())==status["target"]
    assert {p.name for p in (output/"batches").iterdir() if p.is_dir()}==set(schedule["panels"])
    from stochastic_voc.mmlupro_numeric_control_online import parent

    reports = {}
    for name,n,seal,role in PANELS:
        panel = schedule["panels"][name]
        assert (panel["questions"],panel["cohort_sha256"],panel["role"])==(n,seal,role)
        cohort = output/panel["cohort"]
        assert portable_voc.hash_file(cohort)==seal
        rows = list(map(json.loads,cohort.read_text().splitlines()))
        report = checked_batches(panel,rows,output/"batches"/name,acquisition["batches"][name],
                                registration,parent.regrade)
        reports[name] = dict(role=role,**report)
    assert sum(report["regraded_outputs"] for report in reports.values())==status["target"]*len(ARMS)
    return dict(registration=registration,acquisition_sha256=portable_voc.hash_file(receipt),
                panels=reports,scope="Each source and each seed is evaluated separately. "
                "The four-question MMLU-Pro panel is diagnostic.")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = audit(root)
    out = root/"INDEPENDENT_VERIFIED.json"
    staged = out.with_suffix(".next")
    staged.write_text(json.dumps(result,indent=2)+"\n")
    staged.replace(out)
    print(json.dumps({name:{"states":data["regraded_outputs"]//len(ARMS),
                            "pass_both_seeds":data["pass_both_seeds"]} for name,data in result["panels"].items()},indent=2))
