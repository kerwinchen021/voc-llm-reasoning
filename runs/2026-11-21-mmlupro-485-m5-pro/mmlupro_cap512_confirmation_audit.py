"""Read-only regrade and accounting checks for a completed independent run."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import sys

from mmlupro_cap512_confirmation import ARMS, BATCH, SEAL, SEEDS, STATES, check_candidate
from mmlupro_cap512_continuation import READOUT_MARGIN
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
import portable_voc


def read(path):
    return json.loads(path.read_text())


def check_arm(row_set, ids, seed, arm, subjects, regrade):
    generated,submitted,elapsed = (row_set[key] for key in ("generated","submitted","seconds"))
    assert type(generated) is int and generated>0
    assert type(submitted) is int and submitted>0
    assert math.isfinite(elapsed) and elapsed>0
    rows = row_set["rows"]
    hits, actions, raw = [],Counter(),Counter()
    for key,row in zip(ids,rows,strict=True):
        assert row["seed"]==seed and row.get("problem_id",row.get("id"))==key
        problem = subjects[key]
        if arm=="original70":
            correct,tokens = regrade(row,problem)
            assert tokens==row["output_tokens"]
        else:
            correct = int(grade_answer(row["answer"],problem.answer,problem.grader).correct)
            action = row["action"]
            actions[action] += 1
            charge = row.get("raw_readout")
            assert (charge is not None)==action.startswith("raw_")
            if charge is not None:
                assert 0<charge["generated"]<=generated and 0<charge["submitted"]<=submitted
                assert math.isfinite(charge["margin"])
                adopted = "_guarded_" not in action or charge["margin"]>=READOUT_MARGIN
                assert charge["adopted"]==adopted
                if adopted:
                    assert row["answer"]==r"\boxed{"+charge["value"]+"}"
                raw.update(attempts=1,adopted=int(adopted),generated=charge["generated"],submitted=charge["submitted"])
        assert correct==row["correct"]
        hits.append(correct)
    if arm=="original70":
        assert sum(row["output_tokens"] for row in rows)==generated
        assert sum(row["input_tokens_submitted"] for row in rows)==submitted
    else:
        assert raw["generated"]<=generated and raw["submitted"]<=submitted
    return hits,dict(generated=generated,submitted=submitted,seconds=elapsed),actions,raw


def audit(output):
    status = read(output/"manifest.json")
    if (status["status"],status["states"],status["target"],status["errors"])!=("complete",STATES,STATES,0):
        raise RuntimeError("Independent run is incomplete. No outcome files were opened.")
    from stochastic_voc.mmlupro_numeric_control_online import parent

    registration = output/"REGISTRATION.json"
    lock = portable_voc.hash_file(registration)
    plan, reported = read(registration), read(output/"INDEPENDENT_RESULT.json")
    assert lock==reported["registration"]==status["registration"]
    assert (plan["arms"],plan["seeds"],plan["batch"])==(list(ARMS),list(SEEDS),BATCH)
    assert plan["cohort_sha256"]==SEAL
    for artifact,checksum in plan["artifacts"].items():
        assert portable_voc.hash_file(Path(artifact))==checksum,artifact
    check_candidate(output)
    cohort = output/"cohort847.jsonl"
    assert portable_voc.hash_file(cohort)==SEAL
    subjects = {row["id"]:Problem(row["id"],row["question"],str(row["answer"]),row["grader"])
                for row in map(json.loads,cohort.read_text().splitlines())}
    ids = plan["ids"]
    assert len(set(ids))==len(ids)==len(subjects)==847 and set(ids)==set(subjects)
    batches = output/"batches"
    present = {path.name for path in batches.glob("*.json")}
    assert present==set(reported["batches"]) and len(present)==212
    checks, by_seed, actions = set(),{},{}
    for seed in SEEDS:
        counts,raw,act = Counter(),Counter(),Counter()
        ledger = {arm:Counter() for arm in ARMS}
        for start in range(0,len(ids),BATCH):
            expected = ids[start:start+BATCH]
            filename = f"{start//BATCH:03}-{seed}.json"
            path = batches/filename
            assert portable_voc.hash_file(path)==reported["batches"][filename] and filename not in checks
            checks.add(filename)
            batch = read(path)
            ordered = list(ARMS)
            Random(sha256(f"{lock}|{start}|{seed}".encode()).digest()).shuffle(ordered)
            assert (batch["registration"],batch["ids"],batch["seed"],batch["order"])==(lock,expected,seed,ordered)
            assert set(batch["arms"])==set(ARMS)
            outcomes = []
            for arm in ARMS:
                hit,cost,used,raw_cost = check_arm(batch["arms"][arm],expected,seed,arm,subjects,parent.regrade)
                outcomes.append(hit)
                ledger[arm].update(cost)
                ledger[arm].update(n=len(hit),correct=sum(hit))
                act.update(used)
                raw.update(raw_cost)
            for baseline,candidate in zip(*outcomes,strict=True):
                counts.update({f"{baseline}{candidate}":1})
        assert sum(counts.values())==847
        reference = reported["by_seed"][str(seed)]
        for arm,values in ledger.items():
            previous = reference["arms"][arm]
            assert all(previous[key]==values[key] for key in ("n","correct","generated","submitted"))
            assert math.isclose(previous["seconds"],values["seconds"],abs_tol=1e-8)
            assert previous["total"]==values["generated"]+values["submitted"]
        old,new = (ledger[arm] for arm in ARMS)
        net = counts["01"]-counts["10"]
        delta_pp = 100*net/847
        assert new["correct"]-old["correct"]==net
        # Exact integer equivalent of the registered +0.10 pp and half-generation gates.
        passes = 1000*net>=847 and 2*new["generated"]<=old["generated"]
        assert reference["passes"]==passes and math.isclose(reference["delta_pp"],delta_pp,abs_tol=1e-11)
        assert dict(act)==reported["actions"][str(seed)]
        by_seed[seed] = dict(
            arms=ledger,paired_outcomes=counts,net_correct=net,delta_pp=delta_pp,raw_readout=raw,
            generation_saving_pct=100*(1-new["generated"]/old["generated"]),
            total_saving_pct=100*(1-(new["generated"]+new["submitted"])/(old["generated"]+old["submitted"])),
            seconds_saving_pct=100*(1-new["seconds"]/old["seconds"]),passes=passes)
        actions[seed] = act
        for previous_key,new_key in (("generated_saving_pct","generation_saving_pct"),
                                     ("total_saving_pct","total_saving_pct"),("seconds_saving_pct","seconds_saving_pct")):
            assert math.isclose(reference[previous_key],by_seed[seed][new_key],abs_tol=1e-10)
    assert checks==present and reported["pass_both_seeds"]==all(row["passes"] for row in by_seed.values())
    return dict(registration=lock,source_result=portable_voc.hash_file(output/"INDEPENDENT_RESULT.json"),
        checked_batches=len(checks),regraded_outputs=2*STATES,by_seed=by_seed,actions=actions,
        pass_both_seeds=reported["pass_both_seeds"],
        accounting="Exact baseline generation reconstruction and per-row baseline input sums. The candidate "
        "uses physically metered arm totals; raw readout charges and accept/reject receipts are checked separately.")


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
