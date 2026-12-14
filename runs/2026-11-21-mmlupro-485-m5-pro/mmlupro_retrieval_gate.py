"""Evaluate routing between measured v60 and example-augmented v60 without new calls."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_route_confirmation import REG, SEEDS
import portable_voc


def run(root):
    trial=root/"mmlupro-retrieved-example-development"
    reference=root/"mmlupro-477-route-confirmation"
    prior=root/"mmlupro-477-full-batch-development"
    load=lambda p:json.loads(p.read_text())
    a,b,c=[load(p/"AUDIT.json") for p in (trial,reference,prior)]
    questions={r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    results={}
    for filename,h in sorted(a["batches"].items()):
        files=[item/"batches"/filename for item in (trial,reference,prior)]
        assert [portable_voc.hash_file(f) for f in files]==[h,b["verified_batches"][filename],c["batch_hashes"][filename]]
        demo,ori,old=map(load,files)
        ids,seed=demo["ids"],demo["seed"]
        assert (ids,seed)==(ori["ids"],ori["seed"])==(old["ids"],old["seed"])
        fold=sha256(("retrieval-gate-v1|"+filename.split("-",1)[0]).encode()).digest()[0]%4
        for q,row,base,quick,citation in zip(ids,demo["rows"],ori["arms"]["original70"]["rows"],old["rows"],demo["examples"],strict=True):
            entry=results.setdefault(q,dict(fold=fold,sims=citation,hit={},gen={}))
            assert (entry["fold"],entry["sims"])==(fold,citation)
            entry["hit"][seed]=[base["correct"],quick["correct"],row["correct"]]
            entry["gen"][seed]=[base["output_tokens"],quick["output_tokens"],row["output_tokens"]]
    keys=sorted(results)
    assert len(keys)==128
    hit=np.array([[results[k]["hit"][s] for s in SEEDS] for k in keys],dtype=int)
    gen=np.array([[results[k]["gen"][s] for s in SEEDS] for k in keys],dtype=int)
    folds=np.array([results[k]["fold"] for k in keys])
    sim=np.array([results[k]["sims"][1] for k in keys])
    x=np.column_stack((sim,np.stack([features(questions[k]) for k in keys])))
    y=(hit[:,:,2]-hit[:,:,1]).mean(axis=1,keepdims=True)
    items=np.arange(len(keys))

    def assess(indices, take):
        taken=np.where(take[:,None],2,1)
        h=np.where(taken==2,hit[indices,:,2],hit[indices,:,1])
        g=np.where(taken==2,gen[indices,:,2],gen[indices,:,1])
        return {seed:dict(n=len(indices),correct=int(h[:,i].sum()),
                          accuracy_delta_pp=float(100*(h[:,i]-hit[indices,i,0]).mean()),
                          generated_saving_pct=float(100*(1-g[:,i].sum()/gen[indices,i,0].sum())),
                          examples_used=int(take.sum()))
                for i,seed in enumerate(SEEDS)}

    final=np.zeros(len(keys),dtype=bool)
    configs={}
    for fold in range(4):
        train, test=items[folds!=fold],items[folds==fold]
        if not len(test):
            continue
        recipes=[]
        for threshold in (.0,.15,.25,.35,.45,.60,1.01):
            recipes.append((f"similarity>={threshold}",sim[train]>=threshold,sim[test]>=threshold))
        for penalty in (20.,80.,240.):
            prediction=np.zeros(len(train))
            for g in set(folds[train]):
                left=folds[train]==g
                prediction[left]=fit_ridge(x[train[~left]],x[train[left]],y[train[~left]],penalty)[:,0]
            outside=fit_ridge(x[train],x[test],y[train],penalty)[:,0]
            for cutoff in (0.,.04,.1):
                recipes.append((f"ridge({penalty})>{cutoff}",prediction>cutoff,outside>cutoff))
        feasible=[]
        for config,pick,held in recipes:
            scores=assess(train,pick)
            usable=min(r["generated_saving_pct"] for r in scores.values())
            if usable>=50:
                feasible.append((min(r["accuracy_delta_pp"] for r in scores.values()),usable,config,held))
        if feasible:
            _,_,config,pick=max(feasible,key=lambda row:row[:2])
            configs[fold]=config
            final[test]=pick
    findings=dict(
        audit_sha256=portable_voc.hash_file(trial/"AUDIT.json"),
        selected_by_fold=configs,nested=assess(items,final),
        always_v60=assess(items,np.zeros(len(keys),dtype=bool)),
        always_example=assess(items,np.ones(len(keys),dtype=bool)),
        scope="Both measured branches retain the same frozen model and the same two experiment seeds. The route is shared "
              "by both seeds for each question and is evaluated by complete matched batch groups. This "
              "replay uses measured outputs and does not validate online split batches or independent accuracy.",
    )
    path=trial/"NESTED_ROUTE.json"
    path.write_text(json.dumps(findings,indent=2)+"\n")
    print(json.dumps(findings,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
