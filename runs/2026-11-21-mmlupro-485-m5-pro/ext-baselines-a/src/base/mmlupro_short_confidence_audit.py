"""Test whether draft token confidence predicts the value of paid corrections."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

from mathbench_route_development import fit_ridge, prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


def confidence_features(item):
    data=np.asarray(item["statistics"],dtype=float)
    where=np.asarray(item["local_positions"])
    digit=np.asarray(item["digits"],dtype=bool)
    last=where>=item["generated"]-8
    vector=[]
    for mask in (where>=0,last,digit,last&digit):
        a=data[mask]
        if not len(a):
            vector.extend([0.]*10)
            continue
        vector.extend([len(a),*a.mean(axis=0),*np.quantile(a,.2,axis=0),
                       float(np.mean(a[:,0]<-1)),float(np.mean(a[:,1]<.1)),float(np.mean(a[:,1]<0))])
    return vector


def correctness_quality(x,folds,eligible,hit):
    predictions=np.zeros(len(x))
    for fold in sorted(set(folds)):
        training=(folds!=fold)&eligible
        test=(folds==fold)&eligible
        predictions[test]=fit_ridge(x[training],x[test],hit[training,None],80.)[:,0]
    positive=hit[eligible].astype(bool)
    probability=np.clip(predictions[eligible],0,1)
    n=int(positive.sum())
    m=len(positive)-n
    auc=(rankdata(probability)[positive].sum()-n*(n+1)/2)/(n*m)
    return {"examples":len(positive),"auc":float(auc),"brier":float(np.mean((probability-positive)**2))}


def run(root):
    ref,source,resume,correction,confidence=(root/name for name in (
        "mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development",
        "mmlupro-short-confidence-development"))
    files=[p/n for p,n in ((ref,"AUDIT.json"),(source,"AUDIT.json"),(resume,"ACQUISITION.json"),
                         (correction,"AUDIT.json"),(confidence,"ACQUISITION.json"))]
    a,b,c,d,e=map(read,files)
    manifest=read(confidence/"manifest.json")
    assert (manifest["status"],manifest["states"],manifest["errors"])==("complete",954,0)
    assert e["registration"]["code"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_short_confidence.py"))
    assert e["registration"]["source"]==portable_voc.hash_file(files[1])
    cohort={r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    inputs=audit_v60(root)
    observed={}
    base_features,extra_features,baseline,folds,seeds,metrics,availability,paid=[],[],[],[],[],[],[],[]
    teacher=defaultdict(float)
    live=defaultdict(list)
    for name,digest in sorted(e["batches"].items()):
        paths=[p/"batches"/name for p in (ref,source,resume,correction,confidence)]
        assert list(map(portable_voc.hash_file,paths))==[a["verified_batches"][name],b["batch_hashes"][name],
                                                      c["batches"][name],d["batches"][name],digest]
        old,fast,extended,alternatives,scores=map(read,paths)
        ids,seed=fast["ids"],fast["seed"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (old,extended,alternatives,scores))
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        teacher[seed]+=scores["teacher_seconds"]
        live[seed].extend(scores["live"].values())
        for i,(qid,x,y) in enumerate(zip(ids,old["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(x["problem_id"],x["seed"])==(y["id"],y["seed"])
            assert (qid,seed) not in observed and observed.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            observed[qid,seed]=fold
            offered=options(cohort[qid]["question"])
            values=[float(numeric_value(v)) for v in offered]
            final=proposal(y["accepted"],offered)
            before=proposal((y["answer"] or {}).get("text",""),offered)
            late=y.get("late_readout") or {}
            telemetry=scores["scores"][qid]
            assert telemetry["generated"]==len(y["answer"]["token_ids"])
            base_features.append(np.r_[features(cohort[qid]),draft_features(y,values),prefix_features(y,values),
                bool(late),late.get("margin",0.),final is not None,before is not None,before is not None and before==final])
            extra_features.append(confidence_features(telemetry))
            capped=extended["arms"]["resume"][0][i]
            inc=incumbent(y,capped,inputs[name][i])
            choices=[inc]
            accepts=[True]
            for arm in ARMS:
                trial=alternatives["arms"][arm][0][i] if capped is None else None
                choices.append((trial["correct"],inc[1]+trial["generated"],inc[2]+trial["submitted"]) if trial else inc)
                accepts.append(trial is not None)
            paid.append(telemetry["submitted"] if capped is None else 0)
            metrics.append(choices)
            availability.append(accepts)
            baseline.append((x["correct"],x["output_tokens"],x["output_tokens"]+x["input_tokens_submitted"]))
            folds.append(fold)
            seeds.append(seed)
    assert len(observed)==954 and set(folds)==set(range(5))
    assert e["live_checked"]==32 and all(r["exact_token_match"] for sample in live.values() for r in sample)
    assert max(r["max_absolute_logp_delta"] for sample in live.values() for r in sample)<.05
    names=("continue_if_capped",*ARMS)
    grid=np.asarray(metrics).transpose(2,0,1)
    before=np.asarray(base_features)
    with_confidence=np.c_[before,np.asarray(extra_features)]
    design={"draft_features":before,"with_confidence":with_confidence}
    folds=np.array(folds)
    seeds=np.array(seeds)
    possible=np.array(availability)
    result=stage_replay(names,design,*grid,possible,np.array(baseline),folds,seeds)
    separate=stage_replay(names,{"with_confidence":with_confidence},grid[0],grid[1],grid[2]+np.array(paid)[:,None],
                          possible,np.array(baseline),folds,seeds)
    fit={key:correctness_quality(x,folds,possible[:,2],grid[0,:,0]) for key,x in design.items()}
    observed_live={str(s):dict(matched=len(v),positions=sum(x["positions"] for x in v),
        greatest_absolute_difference=max(x["max_absolute_logp_delta"] for x in v),
        mean_absolute_difference=float(np.average([x["mean_absolute_logp_delta"] for x in v],
                                                   weights=[x["positions"] for x in v]))) for s,v in live.items()}
    out=dict(states=len(observed),batches=len(e["batches"]),runner_sha256=portable_voc.hash_file(Path(__file__)),
        source_digests={str(p.relative_to(root)):portable_voc.hash_file(p) for p in files},
        held_fold_correctness_prediction=fit,live_checks=observed_live,teacher_component_seconds=teacher,
        integrated_replay=result,paid_separate_readout=separate,
        scope="Features from exact draft token IDs by teacher forcing. Forward probabilities were checked against live "
        "emitted probabilities on 32 cases. Integrated replay assumes probability capture while existing tokens decode, "
        "which reuses model logits; separate-readout replay charges every additional submitted prefix. Runtime of the "
        "complete integrated policy was not measured. Both seeds share batch folds and model weights.")
    target=confidence/"AUDIT.json"
    scratch=target.with_suffix(".next")
    scratch.write_text(json.dumps(out,indent=2)+"\n")
    scratch.replace(target)
    print("Verified",len(observed),"states and",len(e["batches"]),"batches.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
