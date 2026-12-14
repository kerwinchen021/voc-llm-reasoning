"""Acquire disjoint training pairs for paid literal exit versus exact same-state continuation."""
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from transformers import AutoTokenizer
import portable_voc
import freeze_abstention_budget as train
import audit_archived_math_concordance as history
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import bind,register
from measure_native_budget_split import CUE
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc.mathqa_original_phase_cost_analysis import feature_layout
from voc_baseline.data import Problem
from voc_baseline.inference import Generation


def run(root):
    legacy=history.legacy
    parent=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896"
    out=parent/"paired-training256";out.mkdir(exist_ok=True)
    src=legacy.OUTPUT/"AUDIT.json";roster=legacy.ROOT/"cohort896.jsonl"
    data={q["id"]:q for q in map(json.loads,roster.read_text().splitlines())}
    keys=sorted(data);group,_=groups(keys,data);family=dict(zip(keys,group.tolist(),strict=True))
    used=set(read(parent/"draft64/REGISTRATION.json")["ids"]);used_groups={family[k] for k in used}
    # Route names are fixed question-only historical program decisions, prior to native inference.
    route=read(legacy.ROOT/"PROGRAM_DECISIONS.json")["programs"]
    ordered=sorted((k for k in keys if family[k] not in used_groups and route[k][0] not in ("existing","expanded")),
        key=lambda k:sha256(("archive-fallback-family-transfer/v1/"+k).encode()).digest())
    ids=[];seen=set()
    for k in ordered:
        if family[k] not in seen:ids.append(k);seen.add(family[k])
        if len(ids)==384:break
    assert len(ids)==384
    train_ids,transfer_ids=ids[:256],ids[256:]
    seal=register(out/"REGISTRATION.json",dict(code=hash_file(Path(__file__)),source=hash_file(src),roster=hash_file(roster),
        routes=hash_file(legacy.ROOT/"PROGRAM_DECISIONS.json"),prior=hash_file(parent/"draft64/literal/PAID.json"),
        training=train_ids,transfer=transfer_ids,seeds=list(legacy.SEEDS),
        scope="Exposed legacy MathQA archive. Exclude all masked-wording/trigram .85 connected families of the earlier 64. Freeze 256 new training and 128 later transfer IDs with one per family, assigned by hash without using results. Only collect the 256 training questions here: compare literal numerical exit at the paid native prefix vs historical same-state completion, including paid read on continuation and upper bound on unlogged restart suffix. Emit actual logits/features/receipts and separate component timing. The 128 later transfer IDs were exposed in earlier legacy studies; their new readouts must wait for a frozen policy."))
    train_set=set(train_ids);native={};tokenizer=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    for name,h in read(src)["batch_hashes"].items():
        path=Path(name);assert hash_file(path)==h
        d=read(path)
        for k,c,o in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k not in train_set:continue
            assert c["route"] not in ("existing","expanded")
            native[k,d["seed"]]=(o if c["route"] in ("projected","two_projected") else c,o)
    assert len(native)==512
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b=None;receipts={};byseed={}
    for seed in legacy.SEEDS:
        tot={a:np.zeros(3,int) for a in ("stop","continue","original")};wall=0.
        for off in range(0,256,8):
            batch=train_ids[off:off+8];f=out/f"{off//8:02d}-{seed}.json"
            if not f.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                cases={};tick=perf_counter()
                for k in batch:
                    r,_=native[k,seed];s=r["original_state"];q=data[k]["question"]
                    opts=q.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    ctx=s["prompt"]+s["reasoning"]+b.finalization_suffix(Generation([],"",s["finish_reason"],0.))+b.encode(CUE)
                    rr=readout(b,scorer_for(b),ctx,[b.encode(v+"}") for v in opts],opts)
                    cases[k]=dict(readout=rr,prefix_generated=len(s["reasoning"]),prefix_input=len(s["prompt"]),
                                  phase=feature_layout(Problem(k,q,"-987654321",data[k]["grader"]),r)[3])
                measured=perf_counter()-tick
                for k in batch:
                    a=cases[k];z=a["readout"];r,o=native[k,seed];q=data[k];p=Problem(k,q["question"],q["answer"],q["grader"])
                    opts=p.question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    output=r"\boxed{"+opts[z["choice"]]+"}";g=a["prefix_generated"]+z["generated"]
                    a["stop"]=[int(legacy.prior.short.score(p,output)),g,g+a["prefix_input"]+z["submitted"]]
                    for arm,row in (("continue",r),("original",o)):
                        hit,g=legacy.regrade(row,p);hi=history.submitted.inputs(row,p.question,tokenizer)[1];t=g+hi
                        if arm=="continue":g+=z["generated"];t+=z["generated"]+z["submitted"]
                        a[arm]=[int(hit),g,t]
                atomic(f,dict(registration=seal,rows=cases,read_seconds=measured))
            d=read(f);assert d["registration"]==seal and set(d["rows"])==set(batch)
            receipts[f.name]=hash_file(f);wall+=d["read_seconds"]
            for row in d["rows"].values():
                for a in tot:tot[a]+=row[a]
        byseed[str(seed)]=dict(totals={a:v.tolist() for a,v in tot.items()},read_seconds=wall)
        print(seed,byseed[str(seed)],flush=True)
    atomic(out/"AUDIT.json",dict(registration=seal,n=256,seeds=legacy.SEEDS,by_seed=byseed,receipts=receipts,independent=False))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
