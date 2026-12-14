"""Compare net-gain routing against separate recovery and regression risks."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge, prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_draft_action_audit import draft_features
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_short_confidence_audit import confidence_features
from mmlupro_two_stage_correction import text_evidence
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


PENALTIES=(20.,80.,240.)
PRICES=(None,0.,.0001,.00025,.0004,.0006,.001,.002,.003,.006)
MODES=("direct_net_gain","separate_events","conditional_risk")


def compare(labels,vector,hits,generated,submitted,available,ref,folds,seeds):
    size=len(labels)
    factual=hits[:,0]
    extra=generated-generated[:,:1]
    ids=np.arange(len(folds))

    def record(batch,decision):
        picked=hits[batch,decision]
        gen=generated[batch,decision]
        total=gen+submitted[batch,decision]
        results={}
        for seed in SEEDS:
            active=seeds[batch]==seed
            orig,baseline_g,baseline_t=ref[batch[active]].sum(axis=0)
            before,after=factual[batch[active]],picked[active]
            results[seed]=dict(n=len(after),correct=int(after.sum()),original_correct=int(orig),
                delta_pp=float(100*(after.sum()-orig)/len(after)),
                generated_saving_pct=float(100*(1-gen[active].sum()/baseline_g)),
                total_saving_pct=float(100*(1-total[active].sum()/baseline_t)),
                gains=int((after>before).sum()),losses=int((after<before).sum()),
                actions=dict(zip(labels,np.bincount(decision[active],minlength=size).tolist(),strict=True)))
        return results

    def predict(train,test,penalty,mode):
        out=np.zeros((len(test),size,2))
        if mode=="conditional_risk":
            fit_rows=train[available[train,1:].any(axis=1)]
            base_p=np.clip(fit_ridge(vector[fit_rows],vector[test],factual[fit_rows,None],penalty)[:,0],0,1)
        for arm in range(1,size):
            using=train[available[train,arm]]
            x_train,x_test=vector[using],vector[test]
            old,new,cost=factual[using],hits[using,arm],extra[using,arm]
            if mode=="direct_net_gain":
                out[:,arm]=fit_ridge(x_train,x_test,np.c_[new-old,cost],penalty)
            elif mode=="separate_events":
                target=np.c_[np.maximum(new-old,0),np.maximum(old-new,0),cost]
                p=fit_ridge(x_train,x_test,target,penalty)
                out[:,arm,0]=np.clip(p[:,0],0,1)-np.clip(p[:,1],0,1)
                out[:,arm,1]=p[:,2]
            else:
                child=[]
                for value in (0,1):
                    members=old==value
                    fit=fit_ridge(x_train[members],x_test,new[members,None],penalty)[:,0]
                    child.append(np.clip(fit,0,1))
                out[:,arm,0]=(1-base_p)*child[0]-base_p*(1-child[1])
                out[:,arm,1]=fit_ridge(x_train,x_test,cost[:,None],penalty)[:,0]
        return out

    def pick(score,using,price):
        if price is None:
            return np.zeros(len(using),dtype=int)
        utility=score[:,:,0]-price*np.maximum(score[:,:,1],0.)
        return np.argmax(np.where(available[using],utility,-np.inf),axis=1)

    reports={}
    for mode in MODES:
        decision=np.zeros(len(ids),dtype=int)
        configs={}
        expected=np.zeros_like(hits,dtype=float)
        for held in sorted(set(folds)):
            training,test=ids[folds!=held],ids[folds==held]
            feasible=[]
            for penalty in PENALTIES:
                predictions=np.empty((len(training),size,2))
                for inner in sorted(set(folds[training])):
                    use=folds[training]==inner
                    predictions[use]=predict(training[~use],training[use],penalty,mode)
                for price in PRICES:
                    observed=record(training,pick(predictions,training,price))
                    saving=min(v["generated_saving_pct"] for v in observed.values())
                    if saving>=50:
                        feasible.append((min(v["delta_pp"] for v in observed.values()),saving,penalty,price))
            if feasible:
                _,_,penalty,price=max(feasible,key=lambda v:v[:2])
            else:
                penalty,price=PENALTIES[0],None
            forecast=predict(training,test,penalty,mode)
            decision[test]=pick(forecast,test,price)
            expected[test]=forecast[:,:,0]
            configs[int(held)]=dict(penalty=penalty,price=price,feasible_inner=len(feasible))
        error={}
        actual=hits-factual[:,None]
        for seed in SEEDS:
            active=(seeds==seed)[:,None]&available&(np.arange(size)[None,:]>0)
            error[seed]=float(np.mean((expected[active]-actual[active])**2))
        reports[mode]=dict(by_seed=record(ids,decision),folds=configs,net_gain_squared_prediction_error=error)
    return reports


def run(root):
    names=("mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development",
        "mmlupro-short-confidence-development")
    dirs=[root/name for name in names]
    paths=[p/name for p,name in zip(dirs,("AUDIT.json","AUDIT.json","ACQUISITION.json","AUDIT.json","ACQUISITION.json"),strict=True)]
    a,b,c,d,e=map(read,paths)
    checks=(a["verified_batches"],b["batch_hashes"],c["batches"],d["batches"],e["batches"])
    cohort={x["id"]:x for x in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    ledger=audit_v60(root)
    design,folds,seeds,ref,trial,available=[],[],[],[],[],[]
    observed={}
    for name in sorted(e["batches"]):
        files=[p/"batches"/name for p in dirs]
        assert [portable_voc.hash_file(p) for p in files]==[x[name] for x in checks]
        old,fast,resume,bounded,telemetry=map(read,files)
        ids,seed=fast["ids"],fast["seed"]
        assert all((x["ids"],x["seed"])==(ids,seed) for x in (old,resume,bounded,telemetry))
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        for i,(qid,left,right) in enumerate(zip(ids,old["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(left["problem_id"],left["seed"])==(right["id"],right["seed"])
            assert (qid,seed) not in observed and observed.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            observed[qid,seed]=fold
            folds.append(fold)
            seeds.append(seed)
            ref.append((left["correct"],left["output_tokens"],left["output_tokens"]+left["input_tokens_submitted"]))
            q=cohort[qid]
            values=options(q["question"])
            numbers=[float(numeric_value(v)) for v in values]
            prev=proposal(right["accepted"],values)
            answer=(right["answer"] or {}).get("text","")
            initial=proposal(answer,values)
            late=right.get("late_readout") or {}
            design.append(np.r_[features(q),draft_features(right,numbers),prefix_features(right,numbers),
                confidence_features(telemetry["scores"][qid]),text_evidence(answer,prev),
                bool(late),late.get("margin",0.),prev is not None,initial is not None,initial==prev])
            capped=resume["arms"]["resume"][0][i]
            base=incumbent(right,capped,ledger[name][i])
            row=[base]
            eligible=[True]
            for arm in ARMS:
                correction=bounded["arms"][arm][0][i] if capped is None else None
                eligible.append(correction is not None)
                row.append((correction["correct"],base[1]+correction["generated"],base[2]+correction["submitted"]) if correction else base)
            trial.append(row)
            available.append(eligible)
    assert len(observed)==954 and set(folds)==set(range(5))
    labels=("continue_if_capped",*ARMS)
    results=compare(labels,np.asarray(design),*np.asarray(trial).transpose(2,0,1),
                    np.asarray(available),np.asarray(ref),np.asarray(folds),np.asarray(seeds))
    folder=root/"mmlupro-factorized-routing-development"
    folder.mkdir(exist_ok=True)
    target=folder/"AUDIT.json"
    tmp=target.with_suffix(".next")
    value=dict(states=len(observed),batches=len(e["batches"]),results=results,
        source_sha256=portable_voc.hash_file(Path(__file__)),
        inputs={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths},
        scope="Nested held-batch replay on physically measured corrections. Identical question splits, draft signals, "
        "pricing grids and actual action costs for the three estimators. No extra model calls or deployment timing.")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(target)
    print(json.dumps({key:item["by_seed"] for key,item in results.items()},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
