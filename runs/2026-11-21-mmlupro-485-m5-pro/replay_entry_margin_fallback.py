"""Calibrate a paid Original70 fallback from old short-answer confidence receipts."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
from mmlupro_blind_option_vectors import atomic
from mmlupro_first_pass_blind import historical, archived_rows, cost
from mmlupro_initial_cap_checkpoint import controls, checked_batch
from mmlupro_prompt_native_live import choose_entry
from mmlupro_v60_submitted_audit import read
import portable_voc


def fire(margin,threshold):
    return margin is not None and margin<=threshold


def run(root):
    folder=root/"mmlu-author-dev-entry-native-transfer"
    frozen=root/"mmlupro-prompt-batch-independent-fresh"
    weights_file=frozen/read(frozen/"REGISTRATION.json")["candidate"]["weights"];weights=read(weights_file)
    rule=weights["folds"]["0"]["entry"]; allowance=rule["configuration"]["allowance_per_question"]
    tok=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    data=defaultdict(list);sources={}
    for study in ("477","485"):
        refs,bank,seeds,batches=controls(root,study);sources.update(refs)
        if study=="477":
            archives,refs=historical(root);sources.update(refs)
            full=read(root/"mmlupro-477-full-batch-development"/"AUDIT.json")
        else:
            source=root/"mmlupro-first-pass-blind-485-development"/"AUDIT.json"
            archives=read(source);sources[str(source.relative_to(root))]=portable_voc.hash_file(source)
        for name,ids,seed,short,_,reference in batches:
            routes=choose_entry([bank[q] for q in ids],weights["entry_categories"],rule)
            if study=="477": raw=archived_rows(root,archives,full,name,ids,seed,short)
            else:
                file=archives["batches"][name];block=checked_batch(root/file["path"],file["sha256"])
                assert block["ids"]==ids and block["seed"]==seed
                raw=block["rows"]
            for qid,route,draw,old in zip(ids,routes,raw,reference["rows"],strict=True):
                if route!="blind_112": continue
                assert qid==old["problem_id"] and seed==old["seed"]
                short_hit,gen,_,_=cost(draw,112,bank[qid],tok)
                profile=draw["profiles"]["112"]
                margin=None if profile["direct_choice"] is not None else profile["readout"]["margin"]
                data[(study,seed)].append((margin,short_hit,gen,old["correct"],old["full_generated_tokens"]))
    def evaluate(threshold):
        totals={}
        for (study,seed),rows in data.items():
            picked=[(s,g,o,og) for m,s,g,o,og in rows if (m is None if threshold is None else fire(m,threshold))]
            net=sum(o-s for s,_,o,_ in picked)
            gen=sum(g for _,_,g,_,_ in rows)+sum(og for _,_,_,og in picked)
            totals[f"{study}/{seed}"]=dict(n=len(rows),starts=len(picked),net_correct=net,
                gain_pp=100*net/len(rows),total_generated=gen,average_generated=gen/len(rows))
        return totals
    candidates=[-1.,0.,.025,.05,.10,.20,.40,.80,1.60,3.20]
    trials=[dict(threshold=t,by_source_seed=evaluate(t)) for t in candidates]
    feasible=[t for t in trials if max(r["average_generated"] for r in t["by_source_seed"].values())<=allowance]
    best=max(feasible,key=lambda t:(min(r["gain_pp"] for r in t["by_source_seed"].values()),
              sum(r["net_correct"] for r in t["by_source_seed"].values()), -t["threshold"]))
    threshold=best["threshold"]
    src=root/"mmlu-author-dev-blind-fusion-replication"/"metal"
    audit=read(src/"RECONCILED.json")
    capture_file=folder/"SHORT_CONFIDENCE.json";confidence=read(capture_file)
    assert audit["complete"] and confidence["source_batches"]==audit["receipts"]
    results={}; ids=defaultdict(list)
    for seed,value in audit["by_seed"].items():
        base=value["arms"]["fusion112"];old=value["arms"]["original70"]
        hits=base["correct"];gen=base["generated"];submitted=base["submitted"]
        count=0
        for name,digest in sorted(audit["receipts"].items()):
            block=checked_batch(src/"batches"/name,digest)
            if str(block["seed"])!=seed:continue
            for row,ref in zip(block["arms"]["fusion112"]["rows"],block["arms"]["original70"]["rows"],strict=True):
                if row["executed_path"]!="blind_112":continue
                key=row["id"];assert ref["problem_id"]==key
                count+=1
                if fire(confidence["records"][f"{key}/{seed}"]["margin"],threshold):
                    ids[seed].append(key)
                    hits+=ref["correct"]-row["correct"]
                    gen+=ref["full_generated_tokens"];submitted+=ref["input_tokens_submitted"]
        assert count==35
        results[seed]=dict(starts=len(ids[seed]),correct=hits,generated=gen,total=gen+submitted,
             delta_pp=100*(hits-old["correct"])/old["n"],generated_saving_pct=100*(1-gen/old["generated"]),
             total_saving_pct=100*(1-(gen+submitted)/(old["generated"]+old["submitted"])))
    atomic(folder/"MARGIN_FALLBACK.json",dict(independent=False,threshold=threshold,source_budget=allowance,trials=trials,
            source_sha256=sources,weights_sha256=portable_voc.hash_file(weights_file),
            capture_sha256=portable_voc.hash_file(capture_file),by_seed=results,selected_questions=ids,
            exploratory_fallback_on_direct_only=evaluate(None),
            runner_sha256=portable_voc.hash_file(Path(__file__)),
            scope="Fit threshold on preassigned historical blind_112 entries using the worst of four source/seed gains subject to the historical 410-token mean allowance in each. Pay all short tokens plus the full Original70 run. Original70 outputs used at their original batch shape, no end-to-end timing."))
    print(threshold,results)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
