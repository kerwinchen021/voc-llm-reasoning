"""Independently reconcile saved paired outputs and meter every fusion branch."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_batch_independent_report import interval
from mmlupro_v60_submitted_audit import read
from run_blind_fusion_replication import ARMS
from stochastic_voc.mmlupro_numeric_control_online import parent
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


def audit_route(rule, tokenizer, native, candidate):
    costs, actions = Counter(), Counter()
    assert candidate["entry_action"] == native["entry_action"]
    assert (candidate["id"], candidate["seed"]) == (native["id"], native["seed"])
    detail = candidate.get("fusion")
    if detail is None:
        if native["answer"] != candidate["answer"]:
            actions["non_fusion_answer_mismatches"] += 1
        return costs, actions
    options, first, short = (detail[key] for key in ("options","initial","short"))
    tokens = [len(tokenizer.encode(value+"}",add_special_tokens=False).ids) for value in options]
    assert first["choice"] == int(np.argmax(first["scores"]))
    assert first["generated"] == tokens[first["choice"]]
    companion = native.get("raw_readout")
    if companion is None:
        actions["first_readout_mismatches"] += 1
    else:
        actions["first_readout_mismatches"] += int(
            (companion["value"],companion["generated"],companion["submitted"]) != (
                options[first["choice"]],first["generated"],first["submitted"]))
    features, pick, gate = rule.first(options,first["scores"],tokens)
    assert gate == (short is not None)
    if gate:
        assert 0 < short["draft_generated"] <= 112 and short["draft_submitted"] > 0
        if short["scores"] is None:
            assert short["generated"] == short["submitted"] == 0
        else:
            assert short["generated"] == tokens[short["choice"]] and short["submitted"] > short["draft_submitted"]
            assert short["choice"] == int(np.argmax(short["scores"]))
        pick = rule.after_short(first["scores"],features,short)
        costs.update(generated=short["draft_generated"]+short["generated"],
                     submitted=short["draft_submitted"]+short["submitted"], decode_requests=1)
        actions["short_starts"] += 1
    assert pick == detail["chosen"] and candidate["answer"] == r"\boxed{" + options[pick] + "}"
    changed = pick != first["choice"]
    assert detail["final_generated"] == (tokens[pick] if changed else 0)
    costs["generated"] += detail["final_generated"]
    actions.update(readouts=1, changed_answers=int(changed))
    return costs, actions


def audit(source, output, model):
    registration = source/"REGISTRATION.json"
    seal = read(registration)
    roster = source/"cohort.jsonl"
    assert portable_voc.hash_file(roster) == seal["roster_sha256"]
    manifest_file = output/"manifest.json"
    manifest = read(manifest_file)
    assert manifest["status"] in ("complete","partial") and manifest["errors"] == 0
    binding = manifest["binding"]
    assert binding["source_registration"] == portable_voc.hash_file(registration)
    assert binding["files"]["model.safetensors"] == seal["model"] and binding["original_q"] == seal["original"]
    tokenizer_file = model/"tokenizer.json"
    assert portable_voc.hash_file(tokenizer_file) == binding["files"]["tokenizer.json"]
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    rule = BlindFusion(seal)
    loaded, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None,path=str(roster)))
    problems = {row.id:row for row in loaded}
    groups, seeds = seal["plan"]["groups"],seal["plan"]["seed"]
    records = manifest["receipts"]
    expected = {f"{group:03d}-{seed}.json" for group in range(len(groups)) for seed in seeds}
    batches = output/"batches"
    assert records.keys() <= expected and records.keys() == {path.name for path in batches.glob("*.json")}
    complete = manifest["status"] == "complete"
    if complete:
        assert records.keys() == expected
    stats = defaultdict(lambda:defaultdict(Counter))
    interventions, deltas, shadows = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    measured_groups = []
    for group,ids in enumerate(groups):
        measured_pair = []
        for i,seed in enumerate(seeds):
            name = f"{group:03d}-{seed}.json"
            if name not in records:
                continue
            offset = (group+i)%len(ARMS)
            order = list(ARMS[offset:] + ARMS[:offset])
            receipt = checked_receipt(batches/name,records[name])
            assert (receipt["ids"],receipt["seed"],receipt["order"],receipt["binding"]) == (ids,seed,order,binding)
            data = receipt["arms"]
            assert set(data) == set(order)
            arms = {}
            for arm in ARMS:
                results, cost, _, _ = check_arm(data[arm],ids,seed,arm,problems,parent.regrade)
                arms[arm] = results
                stats[seed][arm].update(n=len(results),correct=sum(results),**cost)
                if arm != "original70":
                    for expense in ("generated","submitted","decode_requests"):
                        assert data[arm][expense] == sum(row[expense] for row in data[arm]["policy_paths"].values())
            extra, actions = Counter(), Counter()
            for first,second in zip(data["native432"]["rows"],data["fusion112"]["rows"],strict=True):
                cost, used = audit_route(rule,tokenizer,first,second)
                extra.update(cost)
                actions.update(used)
            interventions[seed].update(actions)
            for key in ("generated","submitted","decode_requests"):
                delta = data["fusion112"][key]-data["native432"][key]
                shadows[seed][key+"_unexplained"] += abs(delta-extra[key])
            assert actions["short_starts"] <= actions["readouts"]
            deltas[seed].update(f"{before}{after}" for before,after in zip(
                arms["original70"],arms["fusion112"],strict=True))
            measured_pair.append([[len(ids),sum(arms[arm]),data[arm]["generated"],data[arm]["submitted"],
                                   data[arm]["generated"]+data[arm]["submitted"],data[arm]["seconds"]]
                                  for arm in ("original70","fusion112")])
        if len(measured_pair) == len(seeds):
            measured_groups.append(measured_pair)
    assert sum(stats[seed]["original70"]["n"] for seed in seeds) == manifest["states"]
    assert manifest["target"] == len(problems)*len(seeds)
    ci = interval([measured_groups]) if complete and len(measured_groups)>1 else [None]*len(seeds)
    summaries = {}
    for i,seed in enumerate(seeds):
        old, new = (stats[seed][arm] for arm in ("original70","fusion112"))
        gain = new["correct"]-old["correct"]
        assert gain == deltas[seed]["01"]-deltas[seed]["10"]
        if not old["n"]:
            continue
        assert sum(deltas[seed].values()) == old["n"] == new["n"]
        convergence = all(value == 0 for value in shadows[seed].values())
        summaries[seed] = dict(arms=stats[seed],delta_pp=100*gain/old["n"],
            generated_saving_pct=100*(1-new["generated"]/old["generated"]),
            total_saving_pct=100*(1-(new["generated"]+new["submitted"])/(old["generated"]+old["submitted"])),
            seconds=[old["seconds"],new["seconds"]], paired_transitions=deltas[seed], interventions=interventions[seed],
            extra_meter_vs_native432=shadows[seed], billing_reconciled=convergence, paired_bootstrap_ci95=ci[i],
            passes=complete and gain*1000>=old["n"] and 2*new["generated"]<=old["generated"])
    return dict(independent=False,complete=complete, manifest_sha256=portable_voc.hash_file(manifest_file),
                registration_sha256=portable_voc.hash_file(registration),device=binding["device"],
                checked_states=manifest["states"], regraded_outputs=manifest["states"]*len(ARMS),
                receipts=records, all_seed_gate_pass=complete and all(row["passes"] for row in summaries.values()),
                seeds_with_bill_mismatch=sum(not row["billing_reconciled"] for row in summaries.values()),
                by_seed=summaries)


if __name__ == "__main__":
    source, output, model = (Path(value).resolve() for value in sys.argv[1:])
    report = audit(source,output,model)
    stage = output/"RECONCILED.next"
    stage.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    stage.replace(output/"RECONCILED.json")
    print(json.dumps({key:report[key] for key in ("device","complete","checked_states","regraded_outputs","seeds_with_bill_mismatch")}))
