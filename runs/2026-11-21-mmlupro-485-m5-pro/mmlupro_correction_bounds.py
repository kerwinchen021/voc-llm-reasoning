"""Reconcile the physically measured correction menu and its optimistic cost bound."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(root):
    experiment = root / "mmlupro-bounded-correction-development"
    ref = root / "mmlupro-477-route-confirmation"
    v60 = root / "mmlupro-477-full-batch-development"
    control = json.loads((ref / "AUDIT.json").read_text())
    source = json.loads((v60 / "AUDIT.json").read_text())
    audit = json.loads((experiment / "AUDIT.json").read_text())
    arms = audit["registration"]["arms"]
    assert json.loads((experiment / "manifest.json").read_text())["status"] == "complete"
    totals = defaultdict(lambda: defaultdict(float))
    repairs = defaultdict(list)
    for name, expected in sorted(audit["batches"].items()):
        a, b, c = (p / "batches" / name for p in (ref, v60, experiment))
        assert tuple(map(digest,(a,b,c))) == (
            control["verified_batches"][name],source["batch_hashes"][name],expected,
        )
        old, primary, measured = (json.loads(p.read_text()) for p in (a,b,c))
        seed, ids = measured["seed"], measured["ids"]
        assert (old["ids"],old["seed"]) == (primary["ids"],primary["seed"]) == (ids,seed)
        baseline = old["arms"]["original70"]
        t = totals[seed]
        t["questions"] += len(ids)
        t["original_total"] += baseline["submitted"] + baseline["generated"]
        t["original_generated"] += baseline["generated"]
        t["v60_total"] += primary["submitted"] + primary["generated"]
        t["v60_generated"] += primary["generated"]
        for arm in arms:
            draws,seconds = measured["arms"][arm]
            assert len(draws) == len(ids)
            t[f"{arm}:seconds"] += seconds
            for trial in draws:
                if trial is not None:
                    t[f"{arm}:calls"] += 1
                    t[f"{arm}:input"] += trial["submitted"]
                    t[f"{arm}:generated"] += trial["generated"]
        for i,(before,after) in enumerate(zip(baseline["rows"],primary["rows"],strict=True)):
            t["original_correct"] += before["correct"]
            t["v60_correct"] += after["correct"]
            if not after["correct"]:
                menu = [measured["arms"][arm][0][i] for arm in arms]
                gains = [d["generated"] for d in menu if d and d["correct"]]
                if gains:
                    repairs[seed].append(min(gains))

    output = {}
    for seed, stats in totals.items():
        assert stats["questions"] == 477
        n = stats["questions"]
        needs = max(0,int(stats["original_correct"] - stats["v60_correct"])+1)
        essential = sorted(repairs[seed])[:needs]
        total_at_target = stats["v60_generated"] + sum(essential)
        bound = 100*(1-total_at_target/stats["original_generated"]) if len(essential)==needs else None
        output[seed] = dict(
            n=int(n), correctable_v60_errors=len(repairs[seed]), net_corrections_needed=needs,
            oracle_generated_saving_pct_at_gate=bound,
            original_total_tokens_per_question=stats["original_total"]/n,
            v60_total_tokens_per_question=stats["v60_total"]/n,
            physical_components={
                arm: dict(
                    attempts=int(stats[f"{arm}:calls"]),
                    generated_per_attempt=stats[f"{arm}:generated"]/stats[f"{arm}:calls"],
                    added_submitted_per_attempt=stats[f"{arm}:input"]/stats[f"{arm}:calls"],
                    actual_seconds_per_attempt=stats[f"{arm}:seconds"]/stats[f"{arm}:calls"],
                    full_application_total_per_question=(stats["v60_total"]+stats[f"{arm}:input"]+
                                                         stats[f"{arm}:generated"])/n,
                ) for arm in arms
            },
        )
    receipt=dict(by_seed=output, correction_audit_sha256=digest(experiment/"AUDIT.json"),
                 scope="A hindsight selector uses the correct branch indicators and the smallest physical "
                       "correction costs. It is only a capacity bound. Stage timings are actual and come "
                       "from the correction schedule. Adaptive end-to-end timing remains unmeasured.")
    p = experiment / "PHYSICAL_COST_AND_BOUND.json"
    temp = p.with_suffix(".next")
    temp.write_text(json.dumps(receipt,indent=2)+"\n")
    temp.replace(p)
    print(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
