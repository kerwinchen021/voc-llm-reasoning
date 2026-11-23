"""Physically test the direct readout, rejection path, and baseline on exposed batches."""

import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_confirmation import baseline, check_candidate
from mmlupro_cap512_continuation import READOUT_MARGIN
import mmlupro_cap512_live_gate as live
from mmlupro_cap512_pooled_freeze import RAW_NAME
from mmlupro_cap512_raw_readout import NAME as RAW
from mmlupro_route_confirmation import REG, SEEDS
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    folder = root/RAW_NAME
    _,full = check_candidate(folder)
    proof = read(folder/"AUDIT.json")
    for path,h in proof["products"].items():
        assert portable_voc.hash_file(folder/path)==h
    weights = read(folder/"HELD_FOLD_WEIGHTS.json")
    decisions = {(row["id"],row["seed"]):row for row in map(
        json.loads,(folder/"HELD_DEV_DECISIONS.jsonl").read_text().splitlines())}
    plan = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    subjects = {row["id"]:row for row in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    backend,q,bank = v60.gate.backend_for(REG,plan)
    assert q.sha256==portable_voc.Q_SHA and set(bank)==set(subjects)
    scorer = load_score_module(Path(plan["scorer_path"]))
    warm = backend.prepare("What is two plus three?")
    backend.generate_many([(warm,24,103329+i,True) for i in range(8)])
    front, raw = root/FRONTIER,root/RAW
    hashes = read(raw/"ACQUISITION.json")["batches"]
    originals = read(front/"AUDIT.json")["batches"]

    def execute(batch, exported, fold):
        ids,seed = batch["ids"],batch["seed"]
        return live.collect(backend,q,v60,plan,scorer,[(bank[k],seed) for k in ids],
                            [subjects[k] for k in ids],exported,fold)

    checked,guard = {},None
    for filename,digest in sorted(hashes.items()):
        path = raw/"batches"/filename
        assert portable_voc.hash_file(path)==digest
        block = read(path)
        ids,seed = block["ids"],block["seed"]
        old = [decisions[k,seed] for k in ids]
        direct = [i for i,row in enumerate(old) if row["action"]=="raw_readout_0"]
        if seed not in checked and direct:
            result = execute(block,weights,old[0]["fold"])
            assert [row["action"] for row in result["rows"]]==[row["action"] for row in old]
            for i in direct:
                paid = result["rows"][i]["raw_readout"]
                branch = block["rows"][i]
                assert paid["adopted"]
                assert {k:paid[k] for k in ("value","generated","submitted")}=={
                    k:branch[k] for k in ("value","generated","submitted")}
            checked[seed] = dict(batch=filename,n=len(ids),direct_readouts=len(direct),
                generation_difference=result["generated"]-sum(row["generated"] for row in old),
                submitted_difference=result["submitted"]-sum(row["submitted"] for row in old),
                same_answers_count=sum(row["correct"]==expected["correct"] for row,expected in zip(result["rows"],old,strict=True)))
            if len(checked)==1:
                # Exercise the single full-development checkpoint as well as the held-fold fixture.
                frozen = execute(block,read(full),0)
                checked[seed]["full_candidate_costs"] = [frozen["generated"],frozen["submitted"]]
                original = baseline(backend,q,v60,[(bank[k],seed) for k in ids])
                checked[seed]["original70_costs"] = [original["generated"],original["submitted"]]
        if guard is None:
            low = [i for i,row in enumerate(block["rows"]) if row and row["margin"]<READOUT_MARGIN]
            if low:
                source = front/"batches"/filename
                assert portable_voc.hash_file(source)==originals[filename]
                idx = low[0]
                target = subjects[ids[idx]]["question"]
                old_predict = live.predict
                try:
                    live.predict = lambda *_: "fixed_512"
                    control = execute(block,read(full),0)

                    def reject_only(checkpoint, categories, subject, row, action_names):
                        if subject["question"]==target and row["answer"]["finish_reason"]=="length":
                            return "raw_guarded_readout_0"
                        return "fixed_512"

                    live.predict = reject_only
                    trial = execute(block,read(full),0)
                finally:
                    live.predict = old_predict
                paid = trial["rows"][idx]["raw_readout"]
                assert not paid["adopted"] and paid["margin"]<READOUT_MARGIN
                assert [row["answer"] for row in trial["rows"]]==[row["answer"] for row in control["rows"]]
                assert trial["generated"]-control["generated"]==paid["generated"]
                assert trial["submitted"]-control["submitted"]==paid["submitted"]
                guard = dict(batch=filename,paid_generated=paid["generated"],paid_submitted=paid["submitted"])
        if set(checked)==set(SEEDS) and guard:
            break
    assert set(checked)==set(SEEDS) and guard
    atomic(folder/"RUNTIME_CHECK.json",dict(candidate_sha256=portable_voc.hash_file(full),
        live_runner_sha256=portable_voc.hash_file(Path(live.__file__)),checks=checked,guard_rejection=guard,
        finished=utc(),scope="Exposed development branches only. Verify selected direct readout on each seed, "
        "metered rejection with the original fallback, and an actual matched candidate and Original70 request."))
    print(json.dumps(dict(checks=checked,guard_rejection=guard),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
