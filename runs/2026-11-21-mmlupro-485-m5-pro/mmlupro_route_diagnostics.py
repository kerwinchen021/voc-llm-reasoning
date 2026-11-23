"""Attribute the completed frozen MMLU-Pro comparison to observed stages."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import portable_voc
from mmlupro_route_confirmation import REG


def before_readout(v60, problem, row):
    from voc_controller.state import State

    if row["route"]=="repair":
        text = v60.short.complete_box(r"\boxed{"+row["repair"]["text"])
        assert text is not None
        return text
    if row["route"] in ("restart","fallback"):
        return v60.short.restart_payload(row[row["route"]]["raw"])["text"]
    assert row["route"] in ("stop","normalize","verify")
    state = State.from_dict(row["state"])
    text, actual = v60.interpret(problem,state,row["answer"])
    assert actual==row["route"]
    return text


def run(out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings

    trial = json.loads((out/"AUDIT.json").read_text())
    raw = {r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    cfg,_=settings(REG.with_name("controller.json"))
    problems={p.id:p for p in load_problems(cfg.data)[0]}
    grouped=defaultdict(lambda:defaultdict(int))
    measurement=defaultdict(lambda:defaultdict(int))
    seen=set()
    for name, expected in sorted(trial["verified_batches"].items()):
        f=out/"batches"/name
        assert portable_voc.hash_file(f)==expected
        b=json.loads(f.read_text())
        seed=b["seed"]
        arms=b["arms"]
        gs=measurement[seed]
        gs["physically_scored_option_inputs"]+=arms["choice_route"]["readout_submitted"]
        gs["reported_candidate_total"]+=arms["choice_route"]["submitted"]+arms["choice_route"]["generated"]
        for q,a,c in zip(b["ids"],arms["original70"]["rows"],arms["choice_route"]["rows"],strict=True):
            assert (q,seed) not in seen and q==a["problem_id"]==c["problem_id"]
            seen.add((q,seed))
            earlier = int(c["correct"])
            late = c.get("late_readout")
            if late:
                assert c["policy_route"]=="v60"
                earlier = int(v60.short.score(problems[q],before_readout(v60,problems[q],c)))
            gs["without_readout_correct"] += earlier
            gs["without_readout_output"] += c["output_tokens"]-(late["selected_output_charge"] if late else 0)
            choices = len(raw[q]["author_options"])
            for dimension,key in [
                ("category",raw[q]["category"]),
                ("choices",str(choices)),
                ("policy_route",c["policy_route"]),
                ("native_or_v60_route",c["route"]),
                ("overall","all"),
            ]:
                g=grouped[seed,dimension,key]
                g["n"] += 1
                g["baseline_correct"] += int(a["correct"])
                g["candidate_correct"] += int(c["correct"])
                g["baseline_generated"] += a["output_tokens"]
                g["candidate_generated"] += c["output_tokens"]
                if late:
                    g["readout"] += 1
                    g["readout_gained"] += int(c["correct"] and not earlier)
                    g["readout_lost"] += int(not c["correct"] and earlier)
    assert len(seen)==954
    for seed in trial["by_seed"]:
        sid=int(seed)
        original=trial["by_seed"][seed]["original70"]
        candidate=trial["by_seed"][seed]["choice_route"]
        totals=grouped[sid,"overall","all"]
        assert totals["baseline_correct"]==original["correct"]
        assert totals["candidate_correct"]==candidate["correct"]
        assert totals["n"]==candidate["questions"]==477
        assert totals["readout"]==candidate["readouts"]
        one=measurement[sid]
        one["without_readout_total"]=(
            one["reported_candidate_total"]-one["physically_scored_option_inputs"]
            -(totals["candidate_generated"]-one["without_readout_output"])
        )
        assert (
            totals["candidate_correct"]-one["without_readout_correct"]
            == totals["readout_gained"]-totals["readout_lost"]
        )
    detail={
        "readout_scope":"Removing the readout in the recorded routed policy is an exact regrade and token ledger subtraction. A different deployed mixture, fresh timed intervention or route training requires independent measurement.",
        "by_seed":measurement,
        "breakdown":{"|".join(map(str,k)):v for k,v in grouped.items()},
    }
    p=out/"ROUTE_AND_READOUT_DIAGNOSTICS.json"
    p.write_text(json.dumps(detail,indent=2)+"\n")
    for seed in trial["by_seed"]:
        print(seed, grouped[int(seed),"overall","all"],measurement[int(seed)])


if __name__=="__main__":
    run(Path(sys.argv[1]))

