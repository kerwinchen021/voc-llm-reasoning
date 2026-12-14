"""Allocate the frozen three-action estimates to arriving batches under forecast budgets."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np
from collect_sciq_word_reviews import register
from fit_stream_review import menu,predict,review_cost,summary
from measure_stream_review import ROOT,STUDY,batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


@lru_cache(maxsize=8)
def assignments(n):
    return np.array(list(product(range(3),repeat=n)),dtype=int)


def allocate(model,xx,early,prompts,terminal):
    n=len(xx);pred=predict(model,xx)
    early_bill=np.array([a["kept"]+1+np.array([0,p])+review_cost(a)+a["emit"] for a,p in zip(early,prompts,strict=True)])
    bills=early_bill[:,None,:]+1024*pred[:,:,1:]
    bills=np.maximum(bills,early_bill[:,None,:]-np.array([a["emit"] for a in early])[:,None,None])
    bills[:,0]=early_bill
    # Recover predicted stand-alone Original70 by removing sunk first-stage costs.
    original=np.maximum(1,bills[:,2]-early_bill+np.array([a["emit"] for a in early])[:,None])
    original[:,1]=np.maximum(original[:,1],original[:,0]+prompts)
    caps=original.sum(axis=0)*[.5,1.]
    choices=assignments(n);i=np.arange(n);prices=bills[i,choices].sum(axis=1)
    ok=(prices<=caps).all(axis=1)&~((choices==1)&np.array(terminal)).any(axis=1)
    if ok.any():
        scores=pred[i,choices,0].sum(axis=1)-.1*prices[:,0]/1024.
        sel=choices[np.argmax(np.where(ok,scores,-np.inf))]
    else:
        sel=np.zeros(n,dtype=int)
    return sel,bills[i,sel],dict(predicted_original=original.sum(axis=0).tolist(),caps=caps.tolist(),feasible=bool(ok.any()))


def run(root,role):
    study=root/ROOT/STUDY
    protocol=register(study/"BATCH_BUDGET.json",dict(runner=hash_file(Path(__file__)),frozen=hash_file(study/"FROZEN.json"),
        scope="Exact enumeration per arriving batch of at most 8. Use frozen source Q only, no observed target baseline costs or target labels. Maximize expected correct minus .1 per 1024 generated, under .5 of predicted Original70 generation and 1.0 of its predicted submitted-plus-generated. Sunk paid first reads always billed. If forecasts admit no assignment, stop. Preserve primary fixed-price trial."))
    frozen=read(study/"FROZEN.json");src=study/role
    audits=read(src/"RECEIPTS.json");groups={};infeasible=0;details={}
    for name,(panel,qs,ctrl,_,_) in batches(root,role):
        d=checked_batch(src/name,audits["batches"][name]);rs=[d["rows"][v["id"]] for v in qs]
        rr=[menu(v,c,r) for v,c,r in zip(qs,ctrl,rs,strict=True)]
        sel,forecast,meta=allocate(frozen["model"],[r["x"] for r in rr],[r["early"] for r in rs],[r["prompt"] for r in rs],[r["terminal"] for r in rs])
        infeasible+=not meta["feasible"]
        g=groups.setdefault(panel,([],[]));g[0].extend(rr);g[1].extend(sel)
        details[name]=dict(ids=[r["id"] for r in rr],actions=sel.tolist(),forecast=forecast.tolist(),**meta)
    report={p:summary(rr,ss) for p,(rr,ss) in groups.items()}
    atomic(src/"BATCH_REPLAY.json",dict(protocol=protocol,independent=False,source_in_sample=role=="source",by_panel=report,
                                       infeasible_batches=infeasible,batches=details))
    for p,v in report.items():print(p,[(r["actual"],r["control"],r["actions"]) for r in v.values()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2])
