"""Re-measure just the frozen entry blind_112 subgroups on exposed development questions."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_native_live import blind
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    source=root/"mmlu-author-dev-blind-fusion-replication"
    metal=source/"metal"
    cohort=source/"cohort.jsonl"
    seal=read(source/"REGISTRATION.json")
    audit=read(metal/"RECONCILED.json")
    assert audit["complete"] and audit["device"]=="metal" and not audit["independent"]
    assert audit["seeds_with_bill_mismatch"]==0 and portable_voc.hash_file(cohort)==seal["roster_sha256"]
    _,plan,_,_,binding=inputs(root,model)
    assert binding["files"]==read(metal/"manifest.json")["binding"]["files"]
    backend,_,_=v60.gate.backend_for(REG,plan)
    parent=root/"mmlupro-prompt-batch-independent-fresh"
    scorer=load_score_module(parent/read(parent/"REGISTRATION.json")["scorer"])
    data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(cohort)))
    problems={p.id:p for p in data}
    truth={r["id"]:r for r in map(json.loads,cohort.read_text().splitlines())}
    directory=root/"mmlu-author-dev-entry-blind224"
    batches=directory/"batches"
    batches.mkdir(parents=True,exist_ok=True)
    by_seed=defaultdict(Counter)
    hashes={}
    with (directory/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(source=portable_voc.hash_file(metal/"RECONCILED.json"),caps=[112,224],source_device="metal",
                      runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
                      branch_sha256=portable_voc.hash_file(Path(blind.__code__.co_filename)),
                      scope="After seeing the full development result, test exactly the existing blind_112 entry rows. Retain original group order, seed and score all answers; combine measured component deltas with the frozen policy for cost and accuracy only.")
        registered=directory/"REGISTRATION.json"
        if registered.exists(): assert read(registered)==protocol
        else: atomic(registered,protocol)
        for name,digest in sorted(audit["receipts"].items()):
            original=checked_receipt(metal/"batches"/name,digest)
            arm=original["arms"]["fusion112"]
            selected=[row for row in arm["rows"] if row["executed_path"]=="blind_112"]
            if not selected: continue
            pairs=[(problems[row["id"]],row["seed"]) for row in selected]
            seed=original["seed"]
            order=[112,224] if (int(name[:3])+seal["plan"]["seed"].index(seed))%2==0 else [224,112]
            expected=dict(source=digest,seed=seed,ids=[p.id for p,_ in pairs],order=order,
                          protocol=portable_voc.hash_file(registered))
            path=batches/name
            if path.exists(): rec=read(path)
            else:
                rec=dict(expected,arms={str(cap):blind(backend,v60,scorer,pairs,cap) for cap in order})
                atomic(path,rec)
            assert all(expected[key]==rec[key] for key in expected)
            control,test=(rec["arms"][key] for key in ("112","224"))
            for key in ("generated","submitted","decode_requests"):
                assert control[key]==arm["policy_paths"]["blind_112"][key]
            for base,first,second in zip(selected,control["rows"],test["rows"],strict=True):
                assert base["id"]==first["id"]==second["id"] and base["seed"]==first["seed"]==second["seed"]==seed
                assert base["answer"]==first["answer"] and base["correct"]==first["correct"]
                for row in (first,second):
                    ref=truth[row["id"]]
                    assert grade_answer(row["answer"],ref["answer"],ref["grader"]).correct==row["correct"]
                by_seed[seed].update(n=1,corrected=int(second["correct"]>first["correct"]),
                    regressed=int(second["correct"]<first["correct"]),control_correct=first["correct"],test_correct=second["correct"])
            for tag,block in (("control",control),("test",test)):
                for key in ("generated","submitted","seconds"):
                    by_seed[seed][tag+"_"+key]+=block[key]
            hashes[name]=portable_voc.hash_file(path)
        assert {str(seed) for seed in by_seed}==set(audit["by_seed"])
        for seed,s in by_seed.items():
            old=audit["by_seed"][str(seed)]["arms"]["original70"]
            base=audit["by_seed"][str(seed)]["arms"]["fusion112"]
            s["replay_correct"]=base["correct"]+s["corrected"]-s["regressed"]
            for field in ("generated","submitted"):
                s["replay_"+field]=base[field]+s["test_"+field]-s["control_"+field]
            s["generated_saving_pct"]=100*(1-s["replay_generated"]/old["generated"])
            s["total_saving_pct"]=100*(1-(s["replay_generated"]+s["replay_submitted"])/(old["generated"]+old["submitted"]))
            assert s["n"]==35
        atomic(directory/"AUDIT.json",dict(by_seed=by_seed,receipts=hashes,registration_sha256=portable_voc.hash_file(registered),
            independent=False,real_component_outputs=sum(s["n"]*2 for s in by_seed.values()),full_policy_timing=None))
        print(json.dumps(by_seed,indent=2))


if __name__=="__main__":
    run(*(Path(v).resolve() for v in sys.argv[1:]))
