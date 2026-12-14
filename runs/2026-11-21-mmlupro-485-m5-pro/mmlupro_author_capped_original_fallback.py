"""Physically read earlier Original70 answers after a serial fallback on exposed MMLU."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_author_postreadout_capture import NAME as CAPTURE
from mmlupro_author_recourse_bound import cheapest
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_original_q_checkpoints import CAPS, physical_checkpoints
from mmlupro_postreadout_transfer import NAME as TRANSFER
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


NAME = "mmlu-author-dev-capped-original-fallback"


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60

    root = root.resolve()
    primary = root/PRIMARY
    parent_file = primary/"AUDIT.json"
    parent = read(parent_file)
    saved = root/CAPTURE
    capture_file = saved/"AUDIT.json"
    proof = read(capture_file)
    assert proof["binding"]["development_sha256"]==portable_voc.hash_file(parent_file)
    state = read(saved/"manifest.json")
    assert (state["status"],state["states"],state["errors"])==("complete",43,0)
    assert state["receipts"]==proof["receipts"]
    transfer_file = root/TRANSFER/"AUDIT.json"
    transfer = read(transfer_file)
    assert transfer["sources"][str(capture_file.relative_to(root))]==portable_voc.hash_file(capture_file)
    rule = transfer["winner"]
    selected = {name:{tuple(item) for item in transfer["experiments"][name]["selected_cases"]}
                for name in (rule,"score_vector")}
    plan = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    backend,q,_ = v60.gate.backend_for(REG,plan)
    assert q.sha256==portable_voc.Q_SHA
    bank,_ = load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,
                                     path=str(primary/"cohort.jsonl")))
    problems = {row.id:row for row in bank}
    official = root/"mmlupro-prompt-batch-independent-fresh"
    reg = read(official/"REGISTRATION.json")
    scorer_file = official/reg["scorer"]
    assert portable_voc.hash_file(scorer_file)==reg["artifacts"][reg["scorer"]]
    scorer = load_score_module(scorer_file)
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    variants = defaultdict(dict)
    elapsed = defaultdict(Counter)
    cases = []
    for name,digest in sorted(proof["receipts"].items()):
        observation = checked_receipt(saved/"batches"/name,digest)
        receipt = checked_receipt(primary/"batches"/name,observation["source"])
        assert (receipt["seed"],receipt["registration"]["roster_sha256"]) == (
            observation["seed"],parent["binding"]["roster_sha256"])
        assert parent["batches"][name]==observation["source"]
        seed = receipt["seed"]
        baseline = {row["problem_id"]:row for row in receipt["arms"]["original70"]["rows"]}
        short = {row["id"]:row for row in receipt["arms"]["native432"]["rows"]}
        ids = [row["id"] for row in observation["rows"]]
        known = [problems[key] for key in ids]
        old = [baseline[key] for key in ids]
        for cap in CAPS:
            outcomes,seconds = physical_checkpoints(backend,v60,scorer,known,old,cap)
            elapsed[seed][cap] += seconds
            for key,prior,action in zip(ids,old,outcomes,strict=True):
                gain = action["correct"]-short[key]["correct"]
                cases.append(dict(id=key,seed=seed,cap=cap,base=int(short[key]["correct"]),
                                  full_original=int(prior["correct"]),fallback=action))
                menu = variants[seed].setdefault(key,[])
                if gain>0:
                    menu.append((action["generated"],action["submitted"],f"capped_{cap}"))
                if prior["correct"] and not short[key]["correct"] and cap==CAPS[0]:
                    menu.append((prior["output_tokens"],prior["input_tokens_submitted"],"original70"))
                for label in ("all_truncated",*selected):
                    if label != "all_truncated" and (key,seed) not in selected[label]:
                        continue
                    totals[seed][cap][label].update(gain=gain,generated=action["generated"],submitted=action["submitted"],
                        calls=1,forwards=int(action["added_forward"]))
    assert len({(row["id"],row["seed"],row["cap"]) for row in cases})==len(cases)==len(CAPS)*state["states"]
    report,ceiling = {},{}
    for seed,stats in parent["by_seed"].items():
        old,short = stats["original70"],stats["native432"]
        seed = int(seed)
        report[seed] = {}
        budget = old["generated"]//2-short["generated"]
        needed = max(0,old["correct"]+(old["n"]+999)//1000-short["correct"])
        capped = {key:[row for row in actions if row[2]!="original70"] for key,actions in variants[seed].items()}
        ceiling[seed] = dict(needed=needed,budget=budget,capped_only=cheapest(capped,budget,needed),
                             capped_or_full=cheapest(variants[seed],budget,needed))
        for cap,by_rule in totals[seed].items():
            report[seed][cap] = {}
            for label,extra in by_rule.items():
                correct = short["correct"]+extra["gain"]
                generated = short["generated"]+extra["generated"]
                submitted = short["submitted"]+extra["submitted"]
                report[seed][cap][label] = dict(correct=correct,original_correct=old["correct"],
                    generated=generated,submitted=submitted,generated_saving_pct=100*(1-generated/old["generated"]),
                    total_saving_pct=100*(1-(generated+submitted)/(old["generated"]+old["submitted"])),
                    passes=(correct-old["correct"])*1000>=old["n"] and 2*generated<=old["generated"],added=extra)
    output = root/NAME
    output.mkdir(exist_ok=True)
    audit = dict(states=state["states"],caps=list(CAPS),selected_transfer_rule=rule,by_seed=report,
        readout_seconds=elapsed,hindsight=ceiling,cases=cases,
        source_sha256={str(path.relative_to(root)):portable_voc.hash_file(path)
                       for path in (parent_file,capture_file,transfer_file)},
        runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
        scope="Exposed MMLU development. The short path and the beginning of the fallback were already "
              "measured. Physically score the saved Original70 answer at a shorter cap. Include all paid "
              "short-path and fallback tokens. Wall time covers the additional readout only.")
    path = output/"AUDIT.json"
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    stage.replace(path)
    print(json.dumps(dict(hindsight=ceiling,by_seed=report),indent=2),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
