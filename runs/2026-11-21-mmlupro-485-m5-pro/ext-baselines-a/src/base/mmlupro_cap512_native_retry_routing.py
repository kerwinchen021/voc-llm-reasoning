"""Evaluate paid native retries without reselecting the capped continuation gate."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_native_retry import NAME
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


MODES = ("native_direct", "native_with_readout", "native_guarded_readout")


def account(incumbent, row):
    direct = row["direct_value"] is not None
    after = row["readout"] if not direct else {}
    gen, inp = row["generated"],row["submitted"]
    full_gen, full_in = gen+after.get("selected_output_charge",0),inp+after.get("submitted",0)
    gain = row["correct"]-incumbent[0]
    return [incumbent+(gain if direct else 0,gen,inp),
            incumbent+(gain,full_gen,full_in),
            incumbent+(gain if direct or after["margin"]>=.4 else 0,full_gen,full_in)]


def native_panel(root, sources, batches, keys, labels, ledger, available):
    folder = root/NAME
    path = folder/"ACQUISITION.json"
    acquisition = read(path)
    manifest = read(folder/"manifest.json")
    assert (manifest["status"],manifest["states"],manifest["decode_calls"],manifest["errors"]) == ("complete",954,803,0)
    assert acquisition["registration"] == manifest["registration"] and len(acquisition["batches"]) == batches
    assert acquisition["registration"]["source"] == sources["mmlupro-budget-frontier-live/AUDIT.json"]
    index = {key:i for i,key in enumerate(keys)}
    outcomes = np.repeat(ledger[:,:1],len(MODES),axis=1)
    possible = np.zeros(outcomes.shape[:2],dtype=bool)
    seen = set()
    descriptive, coverage = defaultdict(lambda:defaultdict(Counter)),defaultdict(Counter)
    for file,digest in sorted(acquisition["batches"].items()):
        asset = folder/"batches"/file
        assert portable_voc.hash_file(asset) == digest
        row = read(asset)
        seed = row["seed"]
        for qid,attempt in zip(row["ids"],row["rows"],strict=True):
            key = (qid,seed)
            assert key not in seen
            seen.add(key)
            idx = index[key]
            assert (attempt is not None) == bool(available[idx,len(labels)])
            if attempt is None:
                continue
            base = ledger[idx,0]
            outcomes[idx],possible[idx] = account(base,attempt),True
            old_gain = bool((ledger[idx,len(labels):,0]>base[0]).any())
            new_gain = outcomes[idx,1,0]>base[0]
            coverage[seed].update(can_correct=int(new_gain),newly_correctable=int(new_gain and not old_gain))
            for name,(hit,gen,inp) in zip(MODES,outcomes[idx],strict=True):
                descriptive[seed][name].update(corrects=int(hit>base[0]),regresses=int(hit<base[0]),
                    generated=int(gen-base[1]),submitted=int(inp-base[2]))
    assert seen == set(keys)
    combined = np.concatenate((ledger,outcomes),axis=1)
    enabled = np.column_stack((available,possible))
    sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    return combined,enabled,acquisition,coverage,descriptive


def run(root):
    start = perf_counter()
    prior,sources,batches,keys,labels,arrays,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,available,*refs = arrays
    folder = root/NAME
    combined,enabled,acquisition,coverage,descriptive = native_panel(root,sources,batches,keys,labels,ledger,available)
    menu = (*labels,*INDEPENDENT,*MODES)
    augmented,_ = add_categories(design,keys,REG.with_name("cohort477.jsonl"))
    capped,_ = add_categories(raw,keys,REG.with_name("cohort477.jsonl"))
    predictor = separate_risks(ledger[:,0,0],True)
    baseline_path = prior/"AUDIT.json"
    baseline = read(baseline_path)["with_conditional_risk_at_both_stages"]
    result = {}
    for name in ("native_only","native_and_existing_retries"):
        mask = enabled.copy()
        if name == "native_only":
            mask[:,len(labels):len(labels)+len(INDEPENDENT)] = False
        values = evaluate(design,capped,combined,mask,*refs,None,restart_panel=(augmented,combined,mask),
            restart_predictor=predictor,restart_penalties=PENALTIES,
            continuation_predictor=predictor,continuation_penalties=PENALTIES,
            actions=menu,continuation_labels=labels)
        for seed,row in values["continuation_only"].items():
            expected = baseline["continuation_only"][str(seed)]
            assert all(row[key] == expected[key] for key in ("correct","generated","submitted"))
            assert all(row["actions"][cap] == expected["actions"][cap] for cap in labels)
        result[name] = values
    sources[str(baseline_path.relative_to(root))] = portable_voc.hash_file(baseline_path)
    output = folder/"AUDIT.next"
    output.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-start,
        component_seconds=acquisition["component_seconds"],physical_counts=acquisition["counts"],
        coverage=coverage,descriptive=descriptive,results=result,
        scope="Development only. Complete the already paid native reasoning with a new short sampled terminal draft. "
        "Reuse the original controller's cap gate and fit retry choices independently on held batch groups. "
        "All retry submissions and outputs are charged. Direct-only stops without a readout when the draft yields no "
        "exact option; the confidence guard pays readout even if rejecting. No adaptive end-to-end timing or "
        "model execution on independent questions."),indent=2)+"\n")
    output.replace(folder/"AUDIT.json")
    print(json.dumps({name:value["residual_correction"] for name,value in result.items()},indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--wait" in sys.argv[2:]:
        with (root/NAME/"worker.lock").open() as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
    run(root)
