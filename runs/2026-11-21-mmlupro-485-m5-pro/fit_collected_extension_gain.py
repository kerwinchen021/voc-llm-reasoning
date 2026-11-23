"""Audit phase-one plus continuation receipts; test only the new continuation supervision."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_short_continuation_value import extension_prediction
from continue_capped_short_draft import values
from fit_action_training_phase1 import phase1_data
from fit_sequential_short_vote import observe
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file,Q_SHA
from run_short_draft_repair import prepare
from train_short_pairwise_ranking import assemble,measure
from voc_baseline.inference import derived_seed


def paid_row(q,d,c,a):
    first,extended,ctrl=values(q,d,c,a)
    assert q["id"]==c["problem_id"]==d["id"] and d["draw_seed"]==derived_seed(c["seed"],q["id"],"voc-arc-short-vote-v1-0")
    if a:
        assert a["id"]==q["id"] and len(a["tail_ids"])<=96
        # Learned selection sees the first readout, so it remains on the bill.
        ro=d["readout"];extended=extended+np.array([0,ro["generated"],ro["generated"]+ro["submitted"]])
    menu=np.full((4,3),np.nan)
    menu[0]=first;menu[3]=extended
    return dict(id=q["id"],seed=c["seed"],x=observe(q["question"],d),can_extend=a is not None,menu=menu),ctrl


def load(root,one,capped,smoke):
    study=root/"mmlu-next-action-training";a=read(one/"AUDIT.json");b=read(capped/"AUDIT.json")
    tag=b["binding"];plan=tag["plan"]
    assert plan["parent"]==hash_file(one/"AUDIT.json") and plan["cpu_smoke"] is smoke and a["cpu_smoke"] is smoke
    device="cpu" if smoke else "cuda"
    assert tag["device"]==a["binding"]["device"]==device and tag["model"]==a["binding"]["runtime"] and a["binding"]["q"]==Q_SHA
    assert tag["action"]==hash_file(root/"continue_capped_short_draft.py") and tag["runner"]==hash_file(root/"run_phase1_capped_continuations.py")
    for path,audit in ((one,a),(capped,b)):
        manifest=read(path/"manifest.json")
        assert manifest["status"]=="complete" and manifest["receipts"]==audit["receipts"] and manifest["binding"]==audit["binding"]
    assert set(b["receipts"])==set(a["receipts"]) and len(a["receipts"])==(1 if smoke else 32)
    if smoke:
        with ZipFile(study/"panfeng-action-training-phase1.zip") as z:raw=z.read("study/old-smoke.jsonl")
        assert sha256(raw).hexdigest()==a["binding"]["roster"];q=json.loads(raw);bank={q["id"]:q}
    else:
        roster,_=phase1_data(study,one);bank={q["id"]:q for q,_,_ in roster}
    stats=Counter();eligible=Counter();rows=[];keys=set()
    for name,h in sorted(a["receipts"].items()):
        raw=checked_batch(one/"batches"/name,h);branch=checked_batch(capped/"batches"/name,b["receipts"][name])
        assert raw["binding"]==a["binding"] and branch["binding"]==tag and branch["source"]==h
        actual={v["id"]:v for v in branch["rows"]};assert len(actual)==len(branch["rows"])
        for k,v,c in zip(raw["ids"],raw["arms"]["short_vote"]["rows"],raw["arms"]["original70"]["rows"],strict=True):
            d=v["draws"][0];seed=raw["seed"]
            assert v["seed"]==c["seed"]==seed and v["id"]==k and (k,seed) not in keys
            keys.add((k,seed));a2=actual.pop(k,None);r,ctrl=paid_row(bank[k],d,c,a2);rows.append(r)
            fixed=r["menu"][3].copy()
            if a2:
                eligible[str(seed)]+=1;ro=d["readout"]
                fixed-=np.array([0,ro["generated"],ro["generated"]+ro["submitted"]])
                final=a2["readout"] or {};stats.update(collection_generated=len(a2["tail_ids"])+final.get("generated",0),
                                collection_submitted=a2["prefix_len"]+final.get("submitted",0))
            stats.update(states=1,eligible=int(a2 is not None),first_correct=int(r["menu"][0,0]),extend_correct=int(fixed[0]),
                         original_correct=int(ctrl[0]),fixed_policy_gen=int(fixed[1]),fixed_policy_total=int(fixed[2]))
        assert not actual
    assert len(rows)==(1 if smoke else 256) and len({r["id"] for r in rows})==len(bank)
    expected=b["stats"].copy();expected.pop("component_seconds")
    assert stats==Counter(expected) and dict(eligible)==plan["eligible_by_seed"] and stats["eligible"]==plan["new_calls"]
    return rows,dict(phase1=hash_file(one/"AUDIT.json"),capped=hash_file(capped/"AUDIT.json"),stats=stats,
                     distinct_eligible=len({r["id"] for r in rows if r["can_extend"]}))


def run(root,one,capped,output,smoke):
    new,source=load(root,one,capped,smoke)
    if smoke:
        study=root/"mmlu-next-action-training";cpu=study/"capped-action-cpu-check/REAL_CAPPED_CPU.json"
        seal=read(study/"CAPPED_ACTION_TRANSPORT.json")["cpu_positive_fixture"]
        assert hash_file(cpu)==seal["receipt"];record=read(cpu)
        batch=prepare(root)[0][seal["panel"]][seal["source_batch"]]
        q,d,c=next(row for row in batch if row[0]["id"]==seal["id"] and row[2]["seed"]==seal["seed"])
        r,ctrl=paid_row(q,d,c,record["result"]["rows"][0])
        assert r["menu"][0].tolist()==record["first"] and ctrl.tolist()==record["original"]
        ro=d["readout"];assert (r["menu"][3]-np.array([0,ro["generated"],ro["generated"]+ro["submitted"]])).tolist()==record["extended"]
        atomic(output,dict(cpu_smoke=True,training_states_admitted=0,source=source,runner=hash_file(Path(__file__)),
                           positive_fixed_bill=record["extended"],positive_after_readout_bill=r["menu"][3].tolist()))
        return
    pools=assemble(root);assert {r["id"] for r in new}.isdisjoint(r["id"] for rows in pools.values() for r in rows)
    results={}
    for group,rows in pools.items():
        held=[r for r in rows if r["paired"]];train=[r for k,rs in pools.items() if k!=group for r in rs]
        native=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
        base=predict(held,fit(train))
        setups={"native":native,"combined":native+new}
        if source["distinct_eligible"]:setups["cuda_only"]=new
        out={}
        for label,examples in setups.items():
            ext=extension_prediction(examples,held)
            pred=np.concatenate([base,ext[:,None,:]],axis=1)
            u=np.column_stack([np.zeros(len(held)),pred[:,:,0]-.5*np.maximum(0,pred[:,:,1])])
            u[~np.stack([r["available"] for r in held])]=-np.inf;acts=u.argmax(axis=1)
            out[label]=dict(stats=measure(held,acts),choices={r["id"]+"/"+str(r["seed"]):int(i) for r,i in zip(held,acts,strict=True)})
        results[group]=out
    atomic(output,dict(independent=False,source=source,runner=hash_file(Path(__file__)),groups=results,
           scope="Hold out entire native development groups. Only change five-head continuation training examples; old three arms, price, first readout and all target costs remain fixed. CUDA and MLX receipts keep separate provenance. No phase-two repair result or new holdout is needed for this comparison."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("phase1",type=Path);p.add_argument("capped",type=Path)
    p.add_argument("report",type=Path);p.add_argument("--cpu-smoke",action="store_true");args=p.parse_args()
    run(args.root.resolve(),args.phase1.resolve(),args.capped.resolve(),args.report.resolve(),args.cpu_smoke)
