"""Freeze a prompt-only blind-to-native allocation from historical two-seed returns."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from tokenizers import Tokenizer

from mathbench_transfer_fit import features
from mmlupro_blind_option_vectors import atomic
from mmlupro_first_pass_blind import historical, archived_rows, cost
from mmlupro_initial_cap_checkpoint import controls, reconcile, checked_batch
from mmlupro_near_cap_readout import NAME as NEAR
from mmlupro_prompt_native_live import transform_questions
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME="mmlu-author-dev-entry-native-transfer"


def load(root,study,tok):
    sources,bank,seeds,batches=controls(root,study)
    raw_path=root/NEAR/"AUDIT.json"
    raw=read(raw_path)
    assert raw["registration"]["sources"][study]==sources
    base_path=root/("mmlupro-first-pass-blind-development" if study=="477" else "mmlupro-first-pass-blind-485-development")/"AUDIT.json"
    blind_audit=read(base_path)
    if study=="477":
        archives,refs=historical(root)
        full=read(root/"mmlupro-477-full-batch-development"/"AUDIT.json")
        sources.update(refs)
    groups=defaultdict(list)
    totals=defaultdict(lambda:np.zeros((2,3),dtype=int))
    for name,ids,seed,short,long,_ in batches:
        rel=f"{study}/{name}"
        recalls=checked_batch(raw_path.parent/rel,raw["batches"][rel])
        assert (recalls["ids"],recalls["seed"])==(ids,seed)
        if study=="477":
            blind=archived_rows(root,archives,full,name,ids,seed,short)
        else:
            piece=blind_audit["batches"][name]; receipt=checked_batch(root/piece["path"],piece["sha256"])
            assert (receipt["ids"],receipt["seed"])==(ids,seed)
            blind=receipt["rows"]
        for qid,b,n,completed in zip(ids,blind,recalls["arms"]["432"]["rows"],reconcile(long,tok),strict=True):
            cheap=cost(b,112,bank[qid],tok)[:3]
            native=completed if n is None else (n["correct"],n["base_out"]+n["generated"],n["base_in"]+n["submitted"])
            pair=np.array([cheap,native],dtype=int)
            groups[qid].append((seed,pair))
            totals[seed]+=pair
    for seed,total in totals.items():
        sides=(blind_audit["by_seed"][str(seed)]["blind_112"],raw["by_seed"][str(seed)]["direct_432"])
        assert total.tolist()==[[part[k] for k in ("correct","generated","submitted")] for part in sides]
    assert len(groups)==int(study) and all(sorted(s for s,_ in values)==sorted(seeds) for values in groups.values())
    sources.update({str(p.relative_to(root)):portable_voc.hash_file(p) for p in (base_path,raw_path)})
    return [(bank[k],np.mean([v[1][1]-v[1][0] for v in values],axis=0)) for k,values in groups.items()],sources


def fit_predict(training,target):
    def public(row):
        return {k:row[k] for k in ("question","author_format") if k in row}
    train=[public(row) for row,_ in training]
    test=[public(row) for row in target]
    x=np.array([features(row) for row in train]);center=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.1)
    def design(rows):
        dense=((np.array([features(row) for row in rows])-center)/scale).clip(-6,6)
        return hstack([csr_matrix(dense/np.sqrt(x.shape[1])),transform_questions(rows)],format="csr")
    y=np.array([delta[0]-.1*delta[1]/1024 for _,delta in training])
    model=Ridge(alpha=4.,solver="lsqr",tol=1e-9).fit(design(train),y)
    return model.predict(design(test))


def run(root):
    import json
    tok=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    training=[]; refs={}
    for study in ("477","485"):
        data,src=load(root,study,tok);training.extend(data);refs.update(src)
    src=root/"mmlu-author-dev-blind-fusion-replication"
    seal=read(src/"REGISTRATION.json")
    roster=src/"cohort.jsonl"
    assert portable_voc.hash_file(roster)==seal["roster_sha256"]
    target=list(map(json.loads,roster.read_text().splitlines()))
    assert len({row['id'] for row,_ in training})==962 and {row['id'] for row in target}.isdisjoint(row['id'] for row,_ in training)
    scores=dict(zip([row["id"] for row in target],map(float,fit_predict(training,target)),strict=True))
    manifest=read(src/"metal"/"manifest.json")
    assert manifest["status"]=="complete" and manifest["errors"]==0
    plans=[]
    for i,ids in enumerate(seal["plan"]["groups"]):
        groups=[]
        for seed in seal["plan"]["seed"]:
            file=f"{i:03d}-{seed}.json"
            receipt=checked_batch(src/"metal"/"batches"/file,manifest["receipts"][file])
            assert receipt["ids"]==ids
            groups.append([row["id"] for row in receipt["arms"]["fusion112"]["rows"] if row["executed_path"]=="blind_112"])
        assert groups[0]==groups[1]
        eligible=groups[0]
        wins=sorted([q for q in eligible if scores[q]>0],key=lambda q:(-scores[q],q))[:(len(eligible)+1)//2]
        plans.append(dict(eligible=eligible,selected=[q for q in eligible if q in wins]))
    path=root/NAME;path.mkdir(exist_ok=True)
    protocol=dict(independent=False, historical_questions=len(training), rule="Ridge alpha 4; two-seed mean of native432 minus blind112 correctness minus 0.1 times additional generated tokens / 1024. Within each original batch, upgrade at most ceil(eligible / 2) positive-score blind entries, preserving their original order.",
                  models=["no_upgrade","selective","all"],selection_inputs=["question","author_format"],groups=plans,
                  scores=scores,source_sha256=refs,roster_sha256=seal["roster_sha256"],manifest_sha256=portable_voc.hash_file(src/"metal"/"manifest.json"),
                  runner_sha256=portable_voc.hash_file(Path(__file__)))
    out=path/"REGISTRATION.json"
    if out.exists(): assert read(out)==protocol
    else: atomic(out,protocol)
    print(sum(len(g["selected"]) for g in plans),sum(len(g["eligible"]) for g in plans))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
