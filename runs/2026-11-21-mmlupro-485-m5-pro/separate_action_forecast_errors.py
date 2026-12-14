"""Attribute action-selection errors to gain vs cost forecasts under a matched batch budget."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

from audit_short_continuation_value import extension_data,extension_prediction
from fit_eligible_repair_value import expanded
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare


@lru_cache(None)
def assignments(n):
    return np.asarray(list(product(range(4),repeat=n)),np.int8)


def choose(gains,costs,allowed,budget):
    n=len(gains);ids=np.arange(n)
    pool=assignments(n);valid=allowed[ids,pool].all(axis=1)
    pool=pool[valid]
    spent=costs[ids,pool].sum(axis=1)
    budget=max(budget,spent.min())
    ok=spent<=budget+1e-8
    pool=pool[ok];spent=spent[ok]
    utility=gains[ids,pool].sum(axis=1)
    return pool[np.lexsort((spent,-utility))[0]]


def run(root):
    pools=expanded(root);groups=extension_data(root,pools)
    folder=root/"short-draft-continuation-development"
    batches=prepare(root)[0];reg=read(folder/"REGISTRATION.json")
    result={};balances=Counter()
    for target,test in groups.items():
        train=[r for g,rows in pools.items() if g!=target for r in rows]
        extra=[r for g,rows in groups.items() if g!=target for r in rows]
        assert {r["id"] for r in train+extra}.isdisjoint(r["id"] for r in test)
        pred=np.concatenate([predict(test,fit(train)),extension_prediction(extra,test)[:,None,:]],axis=1)
        minimum=np.array([0.,1.,1.])
        increment=np.maximum(minimum,1024*pred[:,:,1])
        initial=np.array([r["v"][0,1] for r in test])
        costs=np.column_stack([initial,initial[:,None]+increment])
        control_estimate=increment[:,1]
        gains=np.column_stack([np.zeros(len(test)),pred[:,:,0]])
        ix={(r["id"],r["seed"]):i for i,r in enumerate(test)}
        seen=set()
        for panel,files in reg["selected"].items():
            if ("ARC" if panel.startswith("ARC-") else panel)!=target:continue
            for name in files:
                batch=batches[panel][name]
                n=len(batch);indices=[ix[q["id"],c["seed"]] for q,_,c in batch];assert not seen.intersection(indices);seen.update(indices)
                rows=[test[i] for i in indices]
                seed=rows[0]["seed"];assert all(r["seed"]==seed for r in rows)
                vals=np.stack([r["menu"] for r in rows]);ctrl=np.stack([r["control"] for r in rows])
                eligible=np.array([[True,r["allowed"],True,r["can_extend"]] for r in rows])
                real_gain=vals[:,:,0]-vals[:,:1,0]
                for gain_name,gg in (("predicted",gains[indices]),("observed",real_gain)):
                    for cost_name,cc,budget in (("predicted",costs[indices],control_estimate[indices].sum()/2),
                                                ("observed",vals[:,:,1],ctrl[:,1].sum()/2)):
                        for carry in (False,True):
                            path=panel,seed,gain_name,cost_name
                            available=budget+(balances[path] if carry else 0)
                            actions=choose(gg,cc,eligible,available)
                            realized=vals[np.arange(n),actions].sum(axis=0)
                            if carry:balances[path]=available-int(realized[1])
                            key=("carry_" if carry else "")+f"{gain_name}_gain_{cost_name}_cost"
                            s=result.setdefault(panel+"/"+str(seed),{}).setdefault(key,Counter())
                            s.update(n=n,correct=int(realized[0]),gen=int(realized[1]),total=int(realized[2]),
                                     control_correct=int(ctrl[:,0].sum()),control_gen=int(ctrl[:,1].sum()),
                                     batches_over_actual_half=int(2*realized[1]>ctrl[:,1].sum()))
        assert seen==set(range(len(test)))
    for k,o in result.items():
        for s in o.values():s["passes_both"]=bool(s["correct"]-s["control_correct"]>=.001*s["n"] and 2*s["gen"]<=s["control_gen"])
        print(k,[(t,s["correct"],s["gen"]) for t,s in o.items()])
    atomic(folder/"FORECAST_ATTRIBUTION.json",dict(independent=False,runner=hash_file(Path(__file__)),
           parent=hash_file(folder/"ACTION_VALUE.json"),by_panel=result,
           scope="Four matched offline conditions. Compare strict per-batch limits and forward carry of the unused budget (or debt) from measured spending in preceding batches of this panel and seed. No borrowing from future batches. Keep original batch membership and action menu. Maximize summed gain at half the batch Original70 generation estimate, breaking ties by lower cost; if even the cheapest selection exceeds the forecast budget use the cheapest feasible ceiling. Observed-cost diagnostic substitutes actual branch costs and actual baseline budget together. Observed-gain diagnostic substitutes realized per-row payoffs. Only predicted/predicted uses deployable inputs. Scores are archived-branch replays; no measured rebatching latency."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
