"""Tighten the topic gate's cost bound using completed extra-320 receipts from 485."""

from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_batch_budget_envelope import held_477
from mmlupro_cap512_frozen_gate import predict
from mmlupro_cap512_live_gate import collect
from mmlupro_cap512_mid_candidate import NAME as FROZEN
from mmlupro_early_stop_conditional_risk import complete_transfer
from mmlupro_fresh_confirmation import candidate_files
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_training_data import load
from mmlupro_prompt_topic_envelope import LABELS,NAME as EARLIER,panel,solve
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-mid-topic-transfer-development"


def frozen_actions(root):
    _,data = load(root)
    actions,matched = incorporate(root,data)
    matched_485 = complete_transfer(root,matched["485"])
    folder = root/FROZEN
    proof = candidate_files(root,folder,Path(collect.__code__.co_filename))
    model = read(proof["weights"])
    gate,categories = model["folds"]["0"],model["categories"]
    _,bank,_,batches = controls(root,"485")
    index = {key:i for i,key in enumerate(matched_485.keys)}
    outcomes,unmeasured = {},set()
    counts = defaultdict(Counter)
    for _,ids,seed,_,base,_ in batches:
        for qid,row in zip(ids,base["rows"],strict=True):
            key = qid,seed
            assert key==(row["id"],row["seed"]) and key not in outcomes
            i = index[key]
            if matched_485.eligible[i,1]:
                assert row["answer"]["finish_reason"]=="length"
                known = {name for name,legal in zip(actions,matched_485.eligible[i],strict=True) if legal}
                action = predict(gate,categories,bank[qid],{"answer":row["answer"]},known)
                outcomes[key] = matched_485.ledger[i,actions.index(action)]
            else:
                action = "fixed_512" if row["answer"] is None else predict(
                    gate,categories,bank[qid],row,gate["restart"]["actions"])
                outcomes[key] = matched_485.ledger[i,0]
                if action!="fixed_512":
                    unmeasured.add(key)
            counts[seed][action] += 1
    assert set(outcomes)==set(matched_485.keys) and all(sum(c.values())==485 for c in counts.values())
    sources = {**matched_485.sources,**{str(f.relative_to(root)):portable_voc.hash_file(f) for f in proof.values()
        if f.is_relative_to(root)}}
    return sources,matched_485.keys,outcomes,unmeasured,counts


def apply_topics(plan,tables,keys,unmeasured):
    results = {}
    for topics,seeds,options,baseline in tables:
        selected = np.array([LABELS.index(plan[tag]) for tag in topics])
        outcome = options[np.arange(len(topics)),selected]
        for seed in map(int,np.unique(seeds)):
            keep = seeds==seed
            hits,generated,submitted = map(int,outcome[keep].sum(axis=0))
            old,old_gen,old_total = map(int,baseline[keep].sum(axis=0))
            undecided = int(sum(a==0 and key in unmeasured for key,a in zip(keys,selected,strict=True)
                                 if key[1]==seed)) if seed in (102529,102533) else 0
            unresolved_paid_hits = sum(int(row[0]) for key,a,row in zip(keys,selected,outcome,strict=True)
                                       if key[1]==seed and a==0 and key in unmeasured) if undecided else 0
            result = dict(n=int(keep.sum()),original_correct=old,generated=generated,submitted=submitted,
                unmeasured_restart_calls=undecided,known_correct=hits-unresolved_paid_hits,
                optimistic_additional_correct=undecided,
                generation_saving_ceiling_pct=100*(1-generated/old_gen),
                total_saving_ceiling_pct=100*(1-(generated+submitted)/old_total),
                meets_necessary_generation_budget=2*generated<=old_gen)
            results[seed] = result
    return results


def run(root):
    sources,late_477 = held_477(root)
    proof,keys,late_485,unmeasured,counts = frozen_actions(root)
    sources.update(proof)
    tables = []
    for tag,late in (("477",late_477),("485",late_485)):
        prov,*values = panel(root,tag,late)
        assert (tag!="485" or np.array_equal(values[1],[key[1] for key in keys]))
        sources.update(prov)
        tables.append(values)
    topic_path = root/EARLIER/"AUDIT.json"
    previous = read(topic_path)["results"]
    sources[str(topic_path.relative_to(root))] = portable_voc.hash_file(topic_path)
    original_bound = {name:apply_topics(v["policy"],tables,keys,unmeasured) for name,v in previous.items()}
    topics = sorted(set(np.concatenate([group[0] for group in tables])))
    tightened = {}
    for unseen in (False,True):
        solved = solve(tables,topics,LABELS,unseen)
        tightened["unseen_short" if unseen else "any"] = dict(best_worst_477_gain=solved["upper_worst_correct_gain"],
            policy=solved["policy"],by_seed=apply_topics(solved["policy"],tables,keys,unmeasured))
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=tightened,previous_topic_policies=original_bound,sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),frozen_485_actions=counts,
        scope="Exposed paired development replay. At 512 on 485 the frozen 477 policy's capped "
        "actions use verified physical receipts. Any selected uncapped restart is not yet measured "
        "and is charged only its paid base generation and input in the bound. Their correctness "
        "is left unresolved. Topic rules are optimized with known 477 outcomes and therefore are "
        "not evidence of prospective accuracy. No end-to-end timing is inferred."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for label,report in tightened.items():
        print(label,report["best_worst_477_gain"],
            {s:(r["known_correct"],round(r["generation_saving_ceiling_pct"],3),r["unmeasured_restart_calls"])
             for s,r in report["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
