"""Replay alternate terminal recovery from exact earlier prefixes of the paid 512 draft."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_continuation import NAME as CONTINUATION
from mmlupro_cap512_joint_routing import load_panel
from mmlupro_cap512_residual_routing import ACTIONS, RESTART, evaluate
from mmlupro_v60_submitted_audit import read, recover
import portable_voc


NAME = "mmlupro-cap512-prefix-recovery-development"
CAPS = (224, 320, 384)
RULES = ("adopt", "margin_advantage", "margin_advantage_half")


def alternatives(root, original, keys, sources):
    sweep = root/FRONTIER
    prior = root/"mmlupro-477-full-batch-development"
    audit = read(sweep/"AUDIT.json")
    prior_audit = prior/"AUDIT.json"
    history = read(prior_audit)
    assert portable_voc.hash_file(prior_audit) == audit["registration"]["source"]
    sources[str(prior_audit.relative_to(root))] = audit["registration"]["source"]
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    index = {key:i for i,key in enumerate(keys)}
    base = original[:, 0]
    ledger = np.repeat(base[:, None], len(CAPS)*len(RULES), axis=1)
    available = np.zeros(ledger.shape[:2], dtype=bool)
    stats = defaultdict(lambda:defaultdict(Counter))
    comparison = defaultdict(Counter)
    seen = set()
    for name, digest in sorted(audit["batches"].items()):
        files = [sweep/"batches"/name, prior/"batches"/name]
        assert list(map(portable_voc.hash_file,files)) == [digest, history["batch_hashes"][name]]
        batch, old = map(read,files)
        ids,seed = batch["ids"],batch["seed"]
        assert (ids,seed) == (old["ids"],old["seed"])
        branches = [batch["arms"][str(cap)] if cap < 384 else old for cap in CAPS]
        inputs = [[recover(row,tokenizer) for row in arm["rows"]] for arm in branches]
        assert all(sum(per_item) == arm["submitted"] for per_item,arm in zip(inputs,branches,strict=True))
        for k,(qid,long) in enumerate(zip(ids,batch["arms"]["512"]["rows"],strict=True)):
            key = (qid,seed)
            assert key not in seen and (long["id"],long["seed"]) == key
            seen.add(key)
            i = index[key]
            incumbent = long["answer"]
            if incumbent is None or incumbent["finish_reason"] == "length":
                continue
            assert int(long["correct"]) == base[i,0]
            any_gain = False
            for cap_index, (cap,arm,per_item) in enumerate(zip(CAPS,branches,inputs,strict=True)):
                if len(incumbent["token_ids"]) <= cap:
                    continue
                short = arm["rows"][k]
                a,b = short["state"],long["state"]
                assert (short["id"],short["seed"]) == key
                assert all(a[field] == b[field] for field in ("prompt", "reasoning", "finish_reason"))
                assert short["answer"]["finish_reason"] == "length" and short["answer"]["token_ids"] == incumbent["token_ids"][:cap]
                shared = {"state":a,"answer":short["answer"]}
                output = short["output_tokens"] - len(a["reasoning"]) - cap
                submitted = per_item[k] - recover(shared,tokenizer)
                assert output >= 0 and submitted >= 0
                now = long.get("late_readout")
                earlier = short.get("late_readout")
                advantage = earlier["margin"] - now["margin"] if earlier and now else -float("inf")
                gain = int(short["correct"]) - int(long["correct"])
                any_gain |= gain > 0
                for m,(rule,accept) in enumerate(zip(RULES,(True,advantage>0.,advantage>.5),strict=True)):
                    j = cap_index*len(RULES)+m
                    ledger[i,j] = base[i] + (gain if accept else 0,output,submitted)
                    available[i,j] = True
                    stats[seed][f"{cap}_{rule}"].update(eligible=1,adopts=int(accept),corrects=int(accept and gain>0),
                        regresses=int(accept and gain<0),generated=output,submitted=submitted)
            existing = any(original[i, a, 0] > base[i,0] for a in RESTART)
            comparison[seed].update(any_earlier_correction=int(any_gain),
                not_correctable_by_existing_retries=int(any_gain and not existing))
    assert seen == set(keys)
    return ledger,available,stats,comparison


def run(root):
    start = perf_counter()
    sources, batches, arrays, keys = load_panel(root,complete_retries=True)
    design, _, ledger, available, *_ = arrays
    outcomes, possible, descriptive, coverage = alternatives(root,ledger,keys,sources)
    control = read(root/CONTINUATION/"AUDIT.json")["result"]["nested"]["raw_capped_draft"]
    names = (*ACTIONS,*(f"recovery_{cap}_{rule}" for cap in CAPS for rule in RULES))
    combined_ledger = np.concatenate((ledger,outcomes),axis=1)
    enabled = np.concatenate((available,possible),axis=1)
    original_pair = {ACTIONS.index(a) for a in ("restart_short","blind_readout_224")}
    result = {}
    for mode in ("prefix_recovery_only", "prefix_recovery_and_two_retries"):
        mask = enabled.copy()
        keep = original_pair if mode.endswith("two_retries") else set()
        mask[:,[j for j in RESTART if j not in keep]] = False
        result[mode] = evaluate(*arrays,control,restart_panel=(design,combined_ledger,mask),actions=names)
    receipt = dict(states=len(keys),batches=batches,sources=sources,runner_sha256=portable_voc.hash_file(Path(__file__)),
        seconds=perf_counter()-start,descriptive=descriptive,correction_coverage=coverage,results=result,
        scope="Development only. Every early alternative reuses a token-for-token verified raw prefix of a completed "
        "cap-512 answer. Charge all earlier-cap recovery generation and its full submitted inputs; do not re-charge "
        "the already paid shared prefix and initial draft. Margin guards charge the attempt even when rejected. "
        "The retry trigger only sees the paid cap-512 output. Cap-512 continuation acts on a disjoint set and is "
        "reproduced exactly by outer fold. No new end-to-end timing or independent validation.")
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    tmp = folder/"AUDIT.next"
    tmp.write_text(json.dumps(receipt,indent=2)+"\n")
    tmp.replace(folder/"AUDIT.json")
    print(json.dumps({n:v["residual_correction"] for n,v in result.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
