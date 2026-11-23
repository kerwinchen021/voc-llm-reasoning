"""Measure short independent solving on the MMLU truncation states without showing the first answer."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_author_postreadout_capture import NAME as CAPTURE
from mmlupro_author_recourse_bound import cheapest
from mmlupro_blind_restart import CAPS, measure
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


NAME = "mmlu-author-dev-blind-fallback"


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60

    root = root.resolve()
    primary = root/PRIMARY
    record = primary/"AUDIT.json"
    base = read(record)
    capture = root/CAPTURE
    proof_file = capture/"AUDIT.json"
    proof = read(proof_file)
    assert proof["binding"]["development_sha256"]==portable_voc.hash_file(record)
    assert proof["observations"]==43
    bank,_ = load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,
                                     path=str(primary/"cohort.jsonl")))
    problems = {row.id:row for row in bank}
    plan = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    backend,q,_ = v60.gate.backend_for(REG,plan)
    assert q.sha256==portable_voc.Q_SHA
    official = root/"mmlupro-prompt-batch-independent-fresh"
    reg = read(official/"REGISTRATION.json")
    scorer_file = official/reg["scorer"]
    assert portable_voc.hash_file(scorer_file)==reg["artifacts"][reg["scorer"]]
    scorer = load_score_module(scorer_file)
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    time = defaultdict(Counter)
    menu = defaultdict(dict)
    cases = {}
    for name,digest in sorted(proof["receipts"].items()):
        observed = checked_receipt(capture/"batches"/name,digest)
        receipt = checked_receipt(primary/"batches"/name,observed["source"])
        assert base["batches"][name] == observed["source"] and receipt["seed"] == observed["seed"]
        old = {row["id"]:row for row in receipt["arms"]["native432"]["rows"]}
        original = {row["problem_id"]:row for row in receipt["arms"]["original70"]["rows"]}
        ids = [row["id"] for row in observed["rows"]]
        seed = observed["seed"]
        blind,elapsed = measure(backend,v60.short,scorer,problems,dict(ids=ids,seed=seed),selected=[True]*len(ids))
        time[seed].update(elapsed)
        for key,row in zip(ids,blind,strict=True):
            first,prior = old[key],original[key]
            assert row is not None and first["raw_readout"] is not None and key not in menu[seed]
            alternatives = menu[seed][key] = []
            if not first["correct"] and prior["correct"]:
                alternatives.append((prior["output_tokens"],prior["input_tokens_submitted"],"original70"))
            cases[f"{key}/{seed}"] = row
            for cap in CAPS:
                profile = row["profiles"][str(cap)]
                assert profile["generated"]==min(cap,len(row["draw"]["token_ids"]))
                assert profile["submitted"]==row["prompt_tokens"]
                direct = profile["direct_choice"]
                full = profile if direct else profile["readout"]
                value = direct or full["choice"]
                assert int(v60.short.score(problems[key],r"\boxed{"+value+"}"))==full["correct"]
                for flavor,use_readout in (("boxed_only",False),("guard_0.4",True),("all_choices",True)):
                    readout = full if use_readout and direct is None else None
                    proposed = bool(direct) or (readout is not None and (flavor=="all_choices" or readout["margin"]>=.4))
                    correct = full["correct"] if proposed else int(first["correct"])
                    action = dict(gain=correct-int(first["correct"]),calls=1,adopted=int(proposed),
                        generated=profile["generated"]+(readout["generated"] if readout else 0),
                        submitted=profile["submitted"]+(readout["submitted"] if readout else 0))
                    totals[seed][cap][flavor].update(**action)
                    if action["gain"]>0:
                        alternatives.append((action["generated"],action["submitted"],f"blind_{cap}_{flavor}"))
    assert len(cases)==proof["observations"]
    result,oracle = {},{}
    for seed,arm in base["by_seed"].items():
        old,short = arm["original70"],arm["native432"]
        n = old["n"]
        seed = int(seed)
        result[seed] = {}
        for cap,actions in totals[seed].items():
            result[seed][cap] = {}
            for flavor,action in actions.items():
                generated = short["generated"]+action["generated"]
                submitted = short["submitted"]+action["submitted"]
                correct = short["correct"]+action["gain"]
                result[seed][cap][flavor] = dict(correct=correct,original_correct=old["correct"],
                    generated=generated,submitted=submitted,generated_saving_pct=100*(1-generated/old["generated"]),
                    total_saving_pct=100*(1-(generated+submitted)/(old["generated"]+old["submitted"])),
                    passes=(correct-old["correct"])*1000>=n and 2*generated<=old["generated"],extra=action)
        needed = max(0,old["correct"]+(n+999)//1000-short["correct"])
        budget = old["generated"]//2-short["generated"]
        short_menu = {key:[action for action in choices if action[2]!="original70"]
                      for key,choices in menu[seed].items()}
        oracle[seed] = dict(needed=needed,budget=budget,blind=cheapest(short_menu,budget,needed),
                            blind_or_full_original=cheapest(menu[seed],budget,needed))
    audit = dict(source_sha256=portable_voc.hash_file(proof_file),runner_sha256=portable_voc.hash_file(Path(__file__)),
                 cases=cases,by_seed=result,hindsight=oracle,measured_branch_seconds=time,independent=False,
                 scope="Exposed development. The model sees only the question and no prior solution or options. "
                      "Option readout is priced when used. Both the 224-token action and the early 112-token "
                      "readout are physically measured. Whole-policy numbers replay the paid actions.")
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    output = folder/"AUDIT.json"
    stage = output.with_suffix(".next")
    stage.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    stage.replace(output)
    print(json.dumps(dict(by_seed=result,hindsight=oracle),indent=2),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
