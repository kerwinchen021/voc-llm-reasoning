"""Cross-fit the next question-only route and calculate its two-action hindsight bound."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mathbench_route_development import fit_ridge, metrics
from mathbench_transfer_fit import features
from mmlupro_route_confirmation import REG, SEEDS
import portable_voc


PENALTIES=(20,80,250)
PRICES=(0.,.000025,.00005,.00010,.00015,.00025,.00040,.00065,.001,.0015,.0025)
WIDTH=128
TOKEN=re.compile(r"[A-Za-z]{2,}|[0-9]+|[%$=+*/^]")


def designs(records):
    fixed=np.stack([features(r) for r in records])
    words=np.zeros((len(records),WIDTH),dtype=float)
    for i,row in enumerate(records):
        stem=row["question"].rsplit(" Answer choices are ",1)[0].lower()
        text=TOKEN.findall(stem)
        tokens=["#" if t.isdigit() else t for t in text]
        counts=Counter(tokens+[" ".join(c) for c in zip(tokens,tokens[1:])])
        for token,count in counts.items():
            index=int(sha256(token.encode()).hexdigest()[:8],16)%WIDTH
            words[i,index]+=np.log1p(count)
        words[i]/=max(1.,np.linalg.norm(words[i]))
    return {"question_features":fixed,"with_text_ngrams":np.column_stack((fixed,words))}


def physical_pairs(control, full):
    cohort=list(map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines()))
    rows={r["id"]:i for i,r in enumerate(cohort)}
    measurements=json.loads((full/"AUDIT.json").read_text())
    reference=json.loads((control/"AUDIT.json").read_text())
    hits=np.zeros((len(rows),len(SEEDS),2),dtype=int)
    cost=hits.copy()
    seen=set()
    for name,h in measurements["batch_hashes"].items():
        source=control/"batches"/name
        actual=full/"batches"/name
        assert portable_voc.hash_file(source)==reference["verified_batches"][name]
        assert portable_voc.hash_file(actual)==h
        a,b=(json.loads(p.read_text()) for p in (source,actual))
        assert (a["ids"],a["seed"])==(b["ids"],b["seed"])
        j=SEEDS.index(a["seed"])
        for q,original,short in zip(a["ids"],a["arms"]["original70"]["rows"],b["rows"],strict=True):
            i=rows[q]
            assert (i,j) not in seen and original["problem_id"]==short["problem_id"]==q
            seen.add((i,j))
            hits[i,j,:]=original["correct"],short["correct"]
            cost[i,j,:]=original["output_tokens"],short["output_tokens"]
    assert len(seen)==954
    return cohort,hits,cost


def bound(hits,cost):
    n=hits.shape[0]
    base_hit=hits[:,:,0].sum(axis=0)
    base_cost=cost[:,:,0].sum(axis=0)
    gain=(hits[:,:,0]-hits[:,:,1]).T
    incremental=(cost[:,:,0]-cost[:,:,1]).T
    needed=base_hit+1-hits[:,:,1].sum(axis=0)
    available=base_cost*.50-cost[:,:,1].sum(axis=0)
    constraints=np.concatenate((gain,incremental),axis=0)
    lows=np.r_[needed,[-np.inf,-np.inf]]
    highs=np.r_[[np.inf,np.inf],available]
    domain=Bounds(np.zeros(n),np.ones(n))
    solved=milp(incremental.sum(axis=0),integrality=np.ones(n),bounds=domain,
                constraints=LinearConstraint(constraints,lows,highs),options={"time_limit":15})
    allowed=milp(incremental.sum(axis=0),integrality=np.ones(n),bounds=domain,
                 constraints=LinearConstraint(gain,needed,[np.inf,np.inf]),options={"time_limit":15})
    def read(solver):
        if solver.x is None:
            return {"solver_status":solver.status,"message":solver.message}
        picks=np.repeat((solver.x>=.5)[:,None],len(SEEDS),axis=1)
        return {"solver_status":solver.status,"metrics":metrics(picks,hits,cost,SEEDS,False)}
    return {
        "scope":"Hindsight upper bound with access to paired labels and cost. Use the same action for both seeds on each question.",
        "joint_constraints":read(solved),"cheapest_if_accuracy_only_constraint":read(allowed),
    }


def evaluate(records,hits,cost):
    fold=np.array([int(sha256(r["id"].encode()).hexdigest()[:8],16)%5 for r in records])
    x=designs(records)
    diff=np.column_stack(((hits[:,:,0]-hits[:,:,1]).mean(axis=1),(cost[:,:,0]-cost[:,:,1]).mean(axis=1)))
    n=len(records)
    picks=np.zeros(n,dtype=bool)
    selected={}
    observed={}
    feasible_development={}

    def decisions(score, price):
        if not np.isfinite(price):
            return np.zeros(len(score),dtype=bool)
        return score[:,0] > price*score[:,1]

    def evaluate_mask(mask,chosen):
        tiled=np.repeat(chosen[:,None],len(SEEDS),axis=1)
        return metrics(tiled,hits[mask],cost[mask],SEEDS,False)

    split_specs=[(name,penalty,price) for name in x for penalty in PENALTIES for price in (*PRICES,float("inf"))]
    for f in range(5):
        keep=fold!=f
        criteria={}
        for name,design in x.items():
            for penalty in PENALTIES:
                score=np.zeros((keep.sum(),2))
                for g in range(5):
                    if g==f:
                        continue
                    inner=(fold!=g)&keep
                    score[fold[keep]==g]=fit_ridge(design[inner],design[fold==g],diff[inner],penalty)
                criteria[name,penalty]=score
        candidates=[]
        for name,penalty,price in split_specs:
            m=evaluate_mask(keep,decisions(criteria[name,penalty],price))
            saving=min(m["generated_saving_pct"].values())
            worst=min(m["delta_pp"].values())
            if saving>=50:
                candidates.append((worst,saving, name=="question_features",str(name),penalty,price))
        feasible_development[f]=len(candidates)
        for nm,design in x.items():
            for pe in PENALTIES:
                est=fit_ridge(design[keep],design[~keep],diff[keep],pe)
                for p in (*PRICES,float("inf")):
                    observed.setdefault((nm,pe,p),np.zeros(n,dtype=bool))[~keep]=decisions(est,p)
        if not candidates:
            selected[f]=None
            continue
        _,_,_,name,penalty,price=max(candidates)
        selected[f]={"features":name,"penalty":penalty,"token_price":price if np.isfinite(price) else None}
        pred=fit_ridge(x[name][keep],x[name][~keep],diff[keep],penalty)
        picks[~keep]=decisions(pred,price)
    diagnostics={str(spec):evaluate_mask(fold>=0,take) for spec,take in observed.items()}
    return {
        "scope":"Question-grouped nested five-fold development; each held-out question uses only its text. The paired full-group branch outcomes were generated before fitting. Generated cost is a full ledger replay.",
        "per_fold_feasible_counts":feasible_development,"selected_folds":selected,
        "nested":evaluate_mask(fold>=0,picks),"fixed_specification_diagnostics":diagnostics,
    }


def main(root):
    check=root/"mmlupro-477-route-confirmation"
    new=root/"mmlupro-477-full-batch-development"
    assert json.loads((new/"manifest.json").read_text())["status"]=="complete"
    records,hits,cost=physical_pairs(check,new)
    receipt={"hindsight":bound(hits,cost),"crossfit":evaluate(records,hits,cost),
             "source_audit_sha256":portable_voc.hash_file(new/"AUDIT.json")}
    (new/"ROUTER_COUNTERFACTUAL_DEVELOPMENT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({k:v for k,v in receipt.items() if k!="crossfit"},indent=2))
    print(json.dumps({k:v for k,v in receipt["crossfit"].items() if k!="fixed_specification_diagnostics"},indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))

