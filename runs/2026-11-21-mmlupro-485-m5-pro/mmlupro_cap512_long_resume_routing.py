"""Compare the longer capped continuation against the previously measured action menu."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_continuation import LABELS, MODES, account
from mmlupro_cap512_joint_routing import INDEPENDENT, load_panel
from mmlupro_cap512_long_resume import LIMIT, NAME
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES as RISK_PENALTIES, add_categories, separate_risks
from mmlupro_draft_action_audit import stage_replay
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read, recover
import portable_voc


def load_panel_with_long_resume(root, matched_retry_receipts=None):
    sources,batches,arrays,keys = load_panel(root,complete_retries=True,matched_retry_receipts=matched_retry_receipts)
    design,raw,ledger,available,original,folds,seeds = arrays
    folder = root/NAME
    manifest = read(folder/"manifest.json")
    path = folder/"ACQUISITION.json"
    captured = read(path)
    assert (manifest["status"],manifest["states"],manifest["decode_calls"],manifest["errors"]) == ("complete",954,151,0)
    assert captured["registration"] == manifest["registration"] and len(captured["batches"]) == batches
    assert all(sources[file] == h for file,h in captured["registration"]["sources"].items())
    source = root/FRONTIER
    frontier = read(source/"AUDIT.json")
    index = {key:i for i,key in enumerate(keys)}
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    extra = np.repeat(ledger[:, :1],len(MODES),axis=1)
    enabled = np.zeros(extra.shape[:2],dtype=bool)
    descriptive = defaultdict(lambda:defaultdict(Counter))
    progress = defaultdict(Counter)
    seen = set()
    for name,h in sorted(captured["batches"].items()):
        files = [folder/"batches"/name,source/"batches"/name]
        assert list(map(portable_voc.hash_file,files)) == [h,frontier["batches"][name]]
        trial, base = map(read,files)
        assert (trial["ids"],trial["seed"],trial["source"]) == (base["ids"],base["seed"],frontier["batches"][name])
        seed = trial["seed"]
        arm = base["arms"]["512"]
        inputs = [recover(row,tokenizer) for row in arm["rows"]]
        assert sum(inputs) == arm["submitted"]
        for qid,branch,row,submitted in zip(trial["ids"],trial["rows"],arm["rows"],inputs,strict=True):
            key = (qid,seed)
            assert key not in seen and (row["id"],row["seed"]) == key
            seen.add(key)
            i = index[key]
            assert (branch is not None) == bool(available[i,1])
            if branch is None:
                continue
            outcomes = account(row,branch,submitted)
            extra[i],enabled[i] = outcomes,True
            old = int(ledger[i,0,0])
            previously_possible = bool((ledger[i,1:len(LABELS),0] > old).any())
            new = max(h for h,*_ in outcomes) > old
            progress[seed].update(cap_states=1,can_correct=int(new),newly_correctable=int(new and not previously_possible))
            for mode,(hit,gen,inp) in zip(MODES,outcomes,strict=True):
                descriptive[seed][mode].update(corrects=int(hit>old),regresses=int(hit<old),
                    generated_delta=int(gen-ledger[i,0,1]),submitted_delta=int(inp-ledger[i,0,2]))
    assert seen == set(keys)
    labels = (*LABELS,*(f"long_{mode}_{LIMIT}" for mode in MODES))
    cap_ledger = np.concatenate((ledger[:,:len(LABELS)],extra),axis=1)
    cap_available = np.column_stack((available[:,:len(LABELS)],enabled))
    # Independently price the same two uncapped retries under the new cap gate.
    kept = {"restart_short","blind_readout_224"}
    recovery = np.column_stack([available[:,len(LABELS)+j] & (action in kept)
                                for j,action in enumerate(INDEPENDENT)])
    joint_ledger = np.concatenate((cap_ledger,ledger[:,len(LABELS):]),axis=1)
    joint_enabled = np.column_stack((cap_available,recovery))
    sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    return (folder,sources,batches,keys,labels,(design,raw,joint_ledger,joint_enabled,original,folds,seeds),
            cap_ledger,cap_available,captured,descriptive,progress)


def run(root):
    clock = perf_counter()
    folder,sources,batches,keys,labels,arrays,cap_ledger,cap_available,captured,descriptive,progress = load_panel_with_long_resume(root)
    design,raw,joint_ledger,joint_enabled,original,folds,seeds = arrays
    measured_caps = stage_replay(labels,{"raw_capped_draft":raw},*cap_ledger.transpose(2,0,1),
                                 cap_available,original,folds,seeds)
    combined = evaluate(design,raw,joint_ledger,joint_enabled,original,folds,seeds,
        measured_caps["nested"]["raw_capped_draft"],actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    augmented, _ = add_categories(design,keys,REG.with_name("cohort477.jsonl"))
    risk = evaluate(design,raw,joint_ledger,joint_enabled,original,folds,seeds,
        measured_caps["nested"]["raw_capped_draft"],restart_panel=(augmented,joint_ledger,joint_enabled),
        restart_predictor=separate_risks(joint_ledger[:,0,0],True),restart_penalties=RISK_PENALTIES,
        actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    capped_design,_ = add_categories(raw,keys,REG.with_name("cohort477.jsonl"))
    risk_predictor = separate_risks(joint_ledger[:,0,0],True)
    capped_risk = evaluate(design,capped_design,joint_ledger,joint_enabled,original,folds,seeds,None,
        restart_panel=(augmented,joint_ledger,joint_enabled),
        restart_predictor=risk_predictor,restart_penalties=RISK_PENALTIES,
        continuation_predictor=risk_predictor,continuation_penalties=RISK_PENALTIES,
        actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    receipt = dict(states=len(keys),batches=batches,sources=sources,seconds=perf_counter()-clock,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        component_seconds=captured["component_seconds"],measured_new_cap=descriptive,
        new_action_coverage=progress,capped_gate=measured_caps,with_residual_correction=combined,
        with_conditional_retry_risk=risk,with_conditional_risk_at_both_stages=capped_risk,
        scope="Development only. Cap-512 continuation options are the measured 112, 224 and 512 added tokens, "
        "with the corresponding alternative paid readouts. Recovery not executed in a branch is not charged. "
        "Capped decisions see the raw draft before any fallback. Two independent retries for other states are "
        "priced separately on held batches. The conditional variants estimate correction and regression separately, "
        "with source benchmark category as a feature. Both seeds of a question stay grouped. No independent holdout "
        "inference or newly measured end-to-end time for these adaptive policies.")
    tmp = folder/"AUDIT.next"
    tmp.write_text(json.dumps(receipt,indent=2)+"\n")
    tmp.replace(folder/"AUDIT.json")
    print(json.dumps(combined["residual_correction"],indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--wait" in sys.argv[2:]:
        with (root/NAME/"worker.lock").open() as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
    run(root)
