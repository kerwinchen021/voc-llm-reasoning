"""Evaluate fitting repair value only on states where the model can buy that action."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from extend_paired_short_training import assemble
from fit_phase2_repair_policy import decide, report
from fit_short_repair_value import data, fit, predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems


def expanded(root):
    groups=data(root)
    folder=root/"additional-short-repair-development"
    audit=read(folder/"AUDIT.json")
    reg=checked_batch(folder/"REGISTRATION.json",audit["registration"])
    assert read(folder/"VERIFIED.json")["source"]==hash_file(folder/"AUDIT.json")
    for section,name in zip(("old","fresh"),PANELS,strict=True):
        base=root/name
        ro=base/"cohort.jsonl"
        assert hash_file(ro)==reg["parents"][section]["roster"]
        records,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(ro)))
        bank={p.id:p for p in records}
        for rel,h in audit["receipts"].items():
            panel,f=rel.split("/")
            if panel!=section:continue
            b=checked_batch(folder/rel,h)
            original=checked_batch(base/"metal/batches"/f,b["base"])["arms"]["original70"]["rows"]
            for key,d,c,r in zip(b["ids"],b["draws"],original,b["fixes"]["rows"],strict=True):
                groups[section].append(assemble(bank[key],d,c,r,section))
    assert all(len({(r["id"],r["seed"]) for r in rows})==len(rows) for rows in groups.values())
    return groups


def eligible_prediction(rows, held):
    keys=np.array([r["id"] for r in rows])
    ids=np.unique(keys)
    allowed=np.array([r["allowed"] for r in rows])
    x=np.stack([r["x"] for r in rows])[allowed]
    z=np.stack([r["x"] for r in held])
    y=np.stack([r["v"][1,:2]-r["v"][0,:2] for r in rows if r["allowed"]]).astype(float)
    y[:,1]/=1024.
    heads=[]
    for j in range(5):
        counts=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True))
        w=np.array([counts[key]/2 for key in keys[allowed]])
        scale=StandardScaler().fit(x,sample_weight=w)
        predictor=Ridge(alpha=20.).fit(scale.transform(x),y,sample_weight=w)
        heads.append(predictor.predict(scale.transform(z)))
    return np.mean(heads,axis=0)


def run(root):
    pools=expanded(root)
    results={}
    for target,held in pools.items():
        train=[r for name,rows in pools.items() if name!=target for r in rows]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in held)
        base=predict(held,fit(train))
        restricted=base.copy()
        restricted[:,0]=eligible_prediction(train,held)
        y=np.stack([r["v"][1,:2]-r["v"][0,:2] for r in held]).astype(float)
        eligible=np.array([r["allowed"] for r in held])
        results[target]=group=dict(n_train=len(train),eligible_train=sum(r["allowed"] for r in train),
                                   n_held=len(held),eligible_held=int(eligible.sum()))
        for label,pred in (("all_states",base),("eligible_only",restricted)):
            a,forecast=decide(held,pred,.5)
            gain=pred[eligible,0,0];cost=1024*np.maximum(pred[eligible,0,1],0)
            group[label]=dict(by_panel=report(held,a,forecast,True),
                              eligible_repair_gain_mse=float(np.mean((gain-y[eligible,0])**2)),
                              eligible_repair_cost_wape_pct=float(100*np.abs(cost-y[eligible,1]).sum()/y[eligible,1].sum()),
                              choices={f'{r["id"]}/{r["seed"]}':int(act) for r,act in zip(held,a,strict=True)})
        print(target,[(k,s["correct"],s["gen"]) for k,s in group["eligible_only"]["by_panel"].items()])
    dest=root/"additional-short-repair-development"
    atomic(dest/"ELIGIBILITY_TRANSFER.json",dict(independent=False,source=hash_file(dest/"VERIFIED.json"),
           runner=hash_file(Path(__file__)),held_groups=results,scope="Leave each full development group out, including both seeds. MMLU groups now 48 questions each, ARC 30. Same five question bootstraps, ridge alpha 20 and price 0.5. Change only the repair head's fit and standardization population. Restart prediction unchanged, unavailable repairs masked at action selection in both variants. Replays bill first + any action; no end-to-end wall timing."))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
