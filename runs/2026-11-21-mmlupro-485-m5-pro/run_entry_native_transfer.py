"""Acquire exact subgroup executions for predeclared development entry policies."""
from collections import Counter, defaultdict
from pathlib import Path
import fcntl
import json
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_native_live import blind, near
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc

from fit_entry_native_transfer import NAME


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    src=root/"mmlu-author-dev-blind-fusion-replication"
    out=root/NAME
    registration=out/"REGISTRATION.json"
    spec=read(registration)
    assert spec["runner_sha256"]==portable_voc.hash_file(Path(__file__).with_name("fit_entry_native_transfer.py"))
    state=src/"metal"/"manifest.json"
    reconciled=read(src/"metal"/"RECONCILED.json")
    assert portable_voc.hash_file(state)==reconciled["manifest_sha256"]==spec["manifest_sha256"]
    assert reconciled["complete"] and not reconciled["seeds_with_bill_mismatch"]
    tasks=src/"cohort.jsonl"
    assert portable_voc.hash_file(tasks)==spec["roster_sha256"]
    q,plan,_,_,binding=inputs(root,model)
    assert binding["files"]==read(state)["binding"]["files"]
    backend,_,_=v60.gate.backend_for(REG,plan)
    parent=root/"mmlupro-prompt-batch-independent-fresh"
    scorer=load_score_module(parent/read(parent/"REGISTRATION.json")["scorer"])
    data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(tasks)))
    bank={row.id:row for row in data}
    truth={r["id"]:r for r in map(json.loads,tasks.read_text().splitlines())}
    records=out/"batches";records.mkdir(exist_ok=True)
    ledger=defaultdict(lambda:defaultdict(Counter)); hashes={}
    seals=dict(registration=portable_voc.hash_file(registration),execution=portable_voc.hash_file(Path(__file__)),
               branches=portable_voc.hash_file(Path(near.__code__.co_filename)))
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,digest in sorted(reconciled["receipts"].items()):
            block=checked_receipt(src/"metal"/"batches"/name,digest)
            group=spec["groups"][int(name[:3])]
            arm=block["arms"]["fusion112"]
            selected={r["id"]:r for r in arm["rows"] if r["executed_path"]=="blind_112"}
            assert list(selected)==group["eligible"]
            seed=block["seed"]; path=records/name
            expected=dict(seals=seals,source=digest,seed=seed)
            if path.exists(): receipt=read(path)
            else:
                measured={}
                allocations={}
                # Same action, seed, ids and subgroup order have exactly one paid receipt.
                for mode in ("selective","all"):
                    upgraded=set(group["selected"] if mode=="selective" else group["eligible"])
                    allocations[mode]=[]
                    for cat in ("blind","native"):
                        ids=[qid for qid in selected if (qid in upgraded)==(cat=="native")]
                        if not ids: continue
                        key=cat+"|"+"|".join(ids);allocations[mode].append(key)
                        if key in measured: continue
                        pairs=[(bank[qid],seed) for qid in ids]
                        if cat=="native":
                            result=near(backend,q,v60,plan,scorer,pairs,432)
                        else:
                            result=blind(backend,v60,scorer,pairs,112)
                        measured[key]=result
                receipt=dict(expected,measurements=measured,allocations=allocations)
                atomic(path,receipt)
            assert all(receipt[k]==v for k,v in expected.items())
            hashes[name]=portable_voc.hash_file(path)
            for mode in ("selective","all"):
                kept=ledger[mode][seed];seen=set()
                upgraded=set(group["selected"] if mode=="selective" else group["eligible"])
                expense=arm["policy_paths"].get("blind_112",{})
                kept.update(base_generated=expense.get("generated",0),base_submitted=expense.get("submitted",0),
                            baseline_branch_seconds=expense.get("seconds",0))
                for key in receipt["allocations"][mode]:
                    action,*ids=key.split("|");rs=receipt["measurements"][key]
                    assert ids==[r["id"] for r in rs["rows"]]
                    assert ids==[qid for qid in selected if (qid in upgraded)==(action=="native")]
                    if action=="blind" and ids==list(selected):
                        assert all(rs[k]==expense[k] for k in ("generated","submitted","decode_requests"))
                        assert all(selected[row["id"]]["answer"]==row["answer"] for row in rs["rows"])
                    for row in rs["rows"]:
                        ref=truth[row["id"]]
                        assert row["id"] not in seen and row["seed"]==seed
                        seen.add(row["id"])
                        assert grade_answer(row["answer"],ref["answer"],ref["grader"]).correct==row["correct"]
                        was=selected[row["id"]]["correct"];hit=row["correct"]
                        kept.update(n=1,native=int(action=="native"),correct=hit,net=hit-was,fixes=int(hit>was),losses=int(hit<was))
                    kept.update(generated=rs["generated"],submitted=rs["submitted"],measured_branch_seconds=rs["seconds"])
                assert seen==set(selected)
        for mode,by_seed in ledger.items():
            for seed,row in by_seed.items():
                base=reconciled["by_seed"][str(seed)]["arms"]
                old,cur=base["original70"],base["fusion112"]
                row["replayed_correct"]=cur["correct"]+row["net"]
                row["replayed_generated"]=cur["generated"]-row["base_generated"]+row["generated"]
                row["replayed_total"]=row["replayed_generated"]+cur["submitted"]-row["base_submitted"]+row["submitted"]
                row["delta_pp"]=100*(row["replayed_correct"]-old["correct"])/old["n"]
                row["generated_saving_pct"]=100*(1-row["replayed_generated"]/old["generated"])
                row["total_saving_pct"]=100*(1-row["replayed_total"]/(old["generated"]+old["submitted"]))
                assert row["n"]==35 and old["n"]==96
        atomic(out/"AUDIT.json",dict(independent=False,source_states=192,receipts=hashes,seals=seals,by_policy=ledger,
                       scope="Measured affected subgroups on Metal. Unaffected paths reused from the same cohort/seed/batches; no end-to-end timing for the mixed 96-question policies. Training used other sources, but these 96 questions informed the choice to study entry."))
        for mode,entries in ledger.items():
            for seed,row in entries.items():print(mode,seed,row["native"],row["correct"],row["replayed_correct"],row["generated_saving_pct"],row["total_saving_pct"])


if __name__=="__main__":
    run(*(Path(x).resolve() for x in sys.argv[1:]))
