"""Physically check the development hypothesis of re-solving directly boxed short answers."""
from collections import Counter,defaultdict
import fcntl
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import parent
    src=root/"mmlu-author-dev-blind-fusion-replication"
    metal=src/"metal"; audit=read(metal/"RECONCILED.json")
    capture=root/"mmlu-author-dev-entry-native-transfer"/"SHORT_CONFIDENCE.json"
    observed=read(capture)
    assert audit["complete"] and audit["seeds_with_bill_mismatch"]==0
    assert observed["source_batches"]==audit["receipts"]
    cohort=src/"cohort.jsonl"
    assert portable_voc.hash_file(cohort)==read(src/"REGISTRATION.json")["roster_sha256"]
    data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(cohort)))
    bank={row.id:row for row in data}
    q,plan,_,_,binding=inputs(root,model)
    assert binding["files"]==read(metal/"manifest.json")["binding"]["files"]
    backend,_,_=v60.gate.backend_for(REG,plan)
    folder=root/"mmlu-author-dev-direct-short-fallback"
    batches=folder/"batches";batches.mkdir(parents=True,exist_ok=True)
    totals=defaultdict(Counter); refs={}
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=dict(capture_sha256=portable_voc.hash_file(capture),reconciled_sha256=portable_voc.hash_file(metal/"RECONCILED.json"),
                  runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
                  scope="Hypothesis chosen after inspecting the direct/readout error decomposition on these same 96 development questions. Charge the full existing policy first. For each blind_112 answer accepted directly without a choice readout, run and adopt a fresh Original70 in the original relative batch order.")
        f=folder/"REGISTRATION.json"
        if f.exists():assert read(f)==seal
        else:atomic(f,seal)
        for name,digest in sorted(audit["receipts"].items()):
            block=checked_batch(metal/"batches"/name,digest);seed=block["seed"]
            chosen=[r for r in block["arms"]["fusion112"]["rows"] if r["executed_path"]=="blind_112"
                    and observed["records"][f'{r["id"]}/{seed}']["direct"]]
            if not chosen:continue
            ids=[row["id"] for row in chosen]
            expected=dict(ids=ids,seed=seed,source=digest,protocol=portable_voc.hash_file(f))
            file=batches/name
            if file.exists():record=read(file)
            else:
                record=dict(expected,original=baseline(backend,q,v60,[(bank[k],seed) for k in ids]))
                atomic(file,record)
            assert all(record[k]==v for k,v in expected.items())
            ref={row["problem_id"]:row for row in block["arms"]["original70"]["rows"]}
            result=record["original"]
            hits,expense,_,_=check_arm(result,ids,seed,"original70",bank,parent.regrade)
            totals[seed].update(expense)
            for row,hit,returned in zip(chosen,hits,result["rows"],strict=True):
                paid=ref[row["id"]]
                totals[seed].update(n=1,correct=hit,prior=row["correct"],full_batch_correct=paid["correct"],
                                    fixes=int(hit>row["correct"]),losses=int(hit<row["correct"]),
                                    batch_score_changes=int(paid["correct"]!=hit))
            refs[name]=portable_voc.hash_file(file)
        for seed,row in totals.items():
            arms=audit["by_seed"][str(seed)]["arms"]
            old,base=arms["original70"],arms["fusion112"]
            assert row["n"]==18
            row["policy_correct"]=base["correct"]+row["correct"]-row["prior"]
            row["policy_generated"]=base["generated"]+row["generated"]
            row["policy_total"]=base["generated"]+base["submitted"]+row["generated"]+row["submitted"]
            row["delta_pp"]=100*(row["policy_correct"]-old["correct"])/old["n"]
            row["generated_saving_pct"]=100*(1-row["policy_generated"]/old["generated"])
            row["total_saving_pct"]=100*(1-row["policy_total"]/(old["generated"]+old["submitted"]))
        atomic(folder/"AUDIT.json",dict(by_seed=totals,receipts=refs,independent=False,real_fallback_outputs=sum(r["n"] for r in totals.values()),
            registration_sha256=portable_voc.hash_file(f),scope="Actual subset-batch Original70 outputs regraded. Add every fallback token to the already-paid frozen policy; grouped components only, no end-to-end timing."))
        print(dict(totals))


if __name__=="__main__":
    run(*(Path(x).resolve() for x in sys.argv[1:]))
