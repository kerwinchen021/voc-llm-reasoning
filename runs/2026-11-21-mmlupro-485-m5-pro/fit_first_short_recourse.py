"""Select thresholds on held-source action value after an actual first short draft."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_sequential_short_vote import load as arc_rows, observe
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
import portable_voc

FRACTIONS=(0., .0625, .125, .1875, .25, .375, .5)
KINDS=("uplift_per_token","uplift","confidence")


def mmlu(root,sect):
    study=root/"first-short-transfer-development"
    reg=read(study/"REGISTRATION.json")
    base=root/PANELS[("old","fresh").index(sect)]
    roster=base/"cohort.jsonl"; manifest=base/"metal/manifest.json"
    assert reg["sources"][sect]==dict(roster=portable_voc.hash_file(roster),manifest=portable_voc.hash_file(manifest))
    hashes=read(manifest)["receipts"]
    q={v["id"]:v for v in map(json.loads,roster.read_text().splitlines())}
    rows=[]
    for prefix in reg["plans"][sect]:
        for seed in reg["seeds"]:
            name=f"{prefix}-{seed}.json";b=checked_batch(base/"metal/batches"/name,hashes[name])
            raw=read(study/sect/name)
            assert (raw["original_sha"],raw["registration"],raw["ids"],raw["seed"])==(hashes[name],portable_voc.hash_file(study/"REGISTRATION.json"),b["ids"],seed)
            for i,d,c in zip(raw["ids"],raw["draws"],b["arms"]["original70"]["rows"],strict=True):
                assert i==d["id"]==c["problem_id"] and c["seed"]==seed
                h=int(grade_answer(r"\boxed{"+d["value"]+"}",q[i]["answer"],q[i]["grader"]).correct)
                short=[h,d["gen"],d["gen"]+d["sub"]]
                orig=[int(c["correct"]),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]]
                rows.append(dict(id=i,seed=seed,x=observe(q[i]["question"],d),short=short,control=orig))
    return rows


def as_array(rows):
    return {k:np.array([r[k] for r in rows]) for k in ("id","seed","x","short","control")}


def risk(model,x):
    if model["kind"]=="confidence":
        return -x[:,1] - 10*x[:,0]
    z=(x-model["mean"])/model["scale"]
    pred=z@np.asarray(model["coef"]).T+model["bias"]
    if model["kind"]=="uplift":
        return pred[:,0]
    return pred[:,0]/np.maximum(128.,np.exp(np.clip(pred[:,1],0,10)))


def fit(d,kind,fraction):
    x=d["x"];sc=StandardScaler().fit(x)
    labels=np.column_stack([d["control"][:,0]-d["short"][:,0],np.log(d["control"][:,1])])
    reg=Ridge(alpha=20.).fit(sc.transform(x),labels)
    model=dict(kind=kind,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=reg.coef_.tolist(),
               bias=reg.intercept_.tolist(),fraction=fraction)
    model["threshold"]=float(np.quantile(risk(model,x),1-fraction,method="higher")) if fraction else None
    return model


def test(model,d):
    mask=np.zeros(len(d["x"]),dtype=bool) if model["threshold"] is None else risk(model,d["x"])>model["threshold"]
    v=d["short"].copy()
    v[mask,0]=d["control"][mask,0]
    v[mask,1:]+=d["control"][mask,1:]
    groups={}
    for seed in np.unique(d["seed"]):
        i=d["seed"]==seed
        hit,gen,total=map(int,v[i].sum(axis=0));c,g,t=map(int,d["control"][i].sum(axis=0))
        groups[str(seed)]=dict(n=int(i.sum()),correct=hit,generated=gen,total=total,referrals=int(mask[i].sum()),
            fixes=int(((v[i,0]>d["short"][i,0])).sum()),losses=int(((v[i,0]<d["short"][i,0])).sum()),
            control_correct=c,control_generated=g,control_total=t)
    return groups,mask


def register(root):
    src=root/"first-short-transfer-development"
    path=src/"RECOURSE_DESIGN.json"
    reg=dict(sha=portable_voc.hash_file(Path(__file__)),kinds=KINDS,fractions=FRACTIONS,
             design="Train on old MMLU32 and ARC-train30. Leave each entire source out in turn to select a referral statistic and score threshold quantile. Accuracy ranking first maximizes worst per-source/per-seed proportional gain, then aggregate hits, then minimizes full tokens; prioritize the 50% generation constraint. Refit on both sources. Fresh MMLU32 is development transfer and cannot select the rule. The first short draw plus every Original70 restart is billed. Selection uses neither the test question's labels nor competing action cost.")
    reg=json.loads(json.dumps(reg))
    if path.exists():assert read(path)==reg
    else:atomic(path,reg)
    return path


def run(root):
    src=root/"first-short-transfer-development";registration=register(root)
    old=mmlu(root,"old");arc,arcsha=arc_rows(root)
    arc=[dict(id=r["id"],seed=r["seed"],x=r["x"],short=r["first"][0],control=r["control"]) for r in arc]
    assert {r["id"] for r in old}.isdisjoint(r["id"] for r in arc)
    sources=[as_array(old),as_array(arc)];trials=[]
    for kind in KINDS:
        for fraction in FRACTIONS:
            cross=[test(fit(sources[1-i],kind,fraction),sources[i])[0] for i in range(2)]
            stats=[r for group in cross for r in group.values()]
            rank=[-max(max(0,2*r["generated"]/r["control_generated"]-1) for r in stats),
                  min((r["correct"]-r["control_correct"])/r["n"] for r in stats),
                  sum(r["correct"] for r in stats),-sum(r["total"] for r in stats)]
            trials.append(dict(kind=kind,fraction=fraction,rank=rank,held_source=cross))
    chosen=max(trials,key=lambda r:r["rank"])
    model=fit(as_array(old+arc),chosen["kind"],chosen["fraction"])
    freeze=src/"RECOURSE_FROZEN.json"
    payload=dict(model=model,selected=chosen,trials=trials,arc=arcsha,registration=portable_voc.hash_file(registration),
                 old={p.name:portable_voc.hash_file(p) for p in sorted((src/"old").glob("*.json"))})
    if freeze.exists():assert read(freeze)==payload
    else:atomic(freeze,payload)
    fresh=mmlu(root,"fresh")
    assert {r["id"] for r in old+arc}.isdisjoint(r["id"] for r in fresh)
    fresh_data=as_array(fresh)
    outcomes,mask=test(model,fresh_data)
    details=[dict(id=r["id"],seed=r["seed"],restart=bool(m)) for r,m in zip(fresh,mask,strict=True)]
    atomic(src/"RECOURSE_TRANSFER.json",dict(independent=False,frozen=portable_voc.hash_file(freeze),by_seed=outcomes,
        fresh={p.name:portable_voc.hash_file(p) for p in sorted((src/"fresh").glob("*.json"))},decisions=details,
        scope="Archived branch composition. Both complete branches charged when restarting. No use of fresh labels during fitting or threshold selection. End-to-end routing time requires a new physical run."))
    print(chosen["kind"],chosen["fraction"],outcomes)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if "--register" in sys.argv:register(root)
    else:run(root)
