"""Regrade four real policies and compare their allocations at measured, matched cost."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from audit_allocation_extended_menu import feasible
import freeze_abstention_budget as train
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_abstention_budget import ARMS, fixed_assignment
from run_common_menu_q import outcome
from voc_baseline.grading import grade_answer


def core_program(q, pr):
    return [int(grade_answer(pr["text"], q["answer"], q["grader"]).correct), pr["gen"], pr["total"]]


def random_comparison(menu, codes, eligible, target):
    # Each draw chooses program uniformly among eligible rows, then original among remaining.
    rng = np.random.default_rng(103327)
    collected = []
    closest = None
    for _ in range(100):
        spend = np.zeros((1000, 2, 3), dtype=np.int64)
        for start in range(0, len(codes), 8):
            sl = slice(start, start+8)
            nprog = sum(c == 2 for c in codes[sl])
            norig = sum(c == 1 for c in codes[sl])
            r = rng.random((1000,8))
            r[:,~eligible[sl]] = np.inf
            pg = np.argsort(r, axis=1)[:,:nprog]
            chosen = np.zeros((1000,8), dtype=int)
            np.put_along_axis(chosen, pg, 2, axis=1)
            r = rng.random((1000,8))
            r[chosen == 2] = np.inf
            np.put_along_axis(chosen, np.argsort(r, axis=1)[:,:norig], 1, axis=1)
            spend += menu[sl][np.arange(8), chosen].sum(axis=1)
        deviation = abs(spend[:,:,1:]/target[:,1:] - 1).max(axis=(1,2))
        idx = int(deviation.argmin())
        if closest is None or deviation[idx] < closest["deviation"]:
            closest = dict(deviation=float(deviation[idx]), totals=spend[idx].tolist())
        collected.append(spend[deviation <= .025])
    selected = np.concatenate(collected)
    return dict(draws=100000, accepted=len(selected), closest=closest, replay_target=target.tolist(),
                mean=selected.mean(axis=0).tolist() if len(selected) else None,
                accuracy_counts95=np.quantile(selected[:,:,0],[.025,.975],axis=0).T.tolist() if len(selected) else None,
                prob_ge_learned_both=float((selected[:,:,0]>=target[:,0]).all(axis=1).mean()) if len(selected) else None)


def run(root):
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32"
    out=study/"live"
    reg=read(study/"REGISTRATION.json")
    s=read(out/"REGISTRATION.json")
    seal=hash_file(out/"REGISTRATION.json")
    assert s["frozen"]==hash_file(study/"FROZEN.json") and reg["source"]==hash_file(train.MATHQA)
    with ZipFile(train.MATHQA) as z:
        author=json.loads(z.read("train.json"))
    qs=[train.question(author,k) for k in reg["ids"]]
    n=len(qs)
    assert n==32 and len(set(reg["ids"]))==32 and set(reg["ids"]).isdisjoint(reg["training_ids"])
    receipts, by_seed = {}, {}
    menu=np.zeros((n,3,2,3),dtype=int)
    eligible=np.zeros(n,dtype=bool)
    choices=np.zeros((2,n),dtype=int)
    for j,seed in enumerate(train.SEEDS):
        actual={arm:[] for arm in ARMS}
        wall={arm:0. for arm in ARMS}
        forecasts=[]
        equivalents={arm:np.zeros(2,dtype=int) for arm in ARMS}
        for block in range(4):
            ix=range(8*block,8*(block+1))
            raw={}
            for arm in ARMS:
                f=out/f"{block}-{seed}-{arm}.json"
                d=read(f)
                assert d["registration"]==seal and set(d["rows"])=={qs[i]["id"] for i in ix} and d["seconds"]>0
                raw[arm]=d["rows"]
                receipts[f.name]=hash_file(f)
                wall[arm]+=d["seconds"]
            ids=[qs[i]["id"] for i in ix]
            expected=fixed_assignment(ids,[raw["learned"][k]["program"] for k in ids],[raw["learned"][k]["code"] for k in ids])
            for i, fixed in zip(ix,expected,strict=True):
                q=qs[i]; k=q["id"]
                a=raw["learned"][k]; h=raw["fixed_quota"][k]
                assert a["program"]==h["program"] and a["draws"]==h["draws"] and h["code"]==fixed
                pr=a["program"]
                if j: assert eligible[i]==bool(pr["text"])
                eligible[i]=bool(pr["text"])
                bill=np.array(a["bill"])
                assert list(bill)==[2,2+sum(d["submitted"] for d in a["draws"])]==h["bill"]
                for arm in ARMS:
                    r=raw[arm][k]
                    result=np.array(core_program(q,r["program"]) if r["code"]==2 else outcome(q,r["result"]))
                    assert result[1]>0 and result[2]>=result[1]
                    if r["code"]==2:
                        equivalents[arm]+=result[1:]
                    if arm in ("learned","fixed_quota"):
                        result[1:]+=bill
                    actual[arm].append(result)
                for code,arm in enumerate(("short","original")):
                    menu[i,code,j]=actual[arm][-1]
                menu[i,2,j]=core_program(q,pr) if eligible[i] else [0,10**8,10**8]
                menu[i,:,j,1:]+=bill
                choices[j,i]=a["code"]
                forecasts.append(a["learned_forecast"][j])
        a=np.array(actual["learned"]); o=np.array(actual["original"]); h=np.array(actual["fixed_quota"])
        replay=menu[np.arange(n),choices[j],j]
        samples=np.random.default_rng(103313).integers(n,size=(20000,n))
        ca=a[samples].sum(axis=1); co=o[samples].sum(axis=1)
        deltas=np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])]
        by_seed[str(seed)]=dict(totals={k:np.sum(v,axis=0).tolist() for k,v in actual.items()},wall=wall,
            wape=(100*abs(np.array(forecasts)-a[:,1:]).sum(axis=0)/a[:,1:].sum(axis=0)).tolist(),
            model_only_tokens={arm:(np.sum(values,axis=0)[1:]-equivalents[arm]).tolist() for arm,values in actual.items()},
            cpu_token_equivalents={arm:val.tolist() for arm,val in equivalents.items()},
            paired95=np.quantile(deltas,[.025,.975],axis=0).T.tolist(),counts=np.bincount(choices[j],minlength=3).tolist(),
            replay_changes=(a!=replay).sum(axis=0).tolist(), vs_fixed_hit_changes=[int((a[:,0]>h[:,0]).sum()),int((a[:,0]<h[:,0]).sum())],
            correct_switch_vs_original=[int((a[:,0]>o[:,0]).sum()),int((a[:,0]<o[:,0]).sum())])
    assert np.array_equal(*choices)
    target=menu[np.arange(n),choices[0]].sum(axis=0)
    ref=np.array([by_seed[str(s)]["totals"]["original"] for s in train.SEEDS])
    random=random_comparison(menu,choices[0],eligible,target)
    oracle=feasible(menu,choices[0],ref,ref[:,0]+1)
    data=dict(registration=seal, auditor=hash_file(Path(__file__)), independent=False, n=n, by_seed=by_seed, receipts=receipts,
              random_same_cost=random, oracle=oracle, program_eligible=int(eligible.sum()),
              scope="MathQA author-training, 32 prospective development questions. Ordinary whole-question paired bootstrap within this panel. Measured four policies; fixed_quota is matched on counts not actual costs. Random is sampled action replay filtered on both seed costs, with no runtime estimate. Oracle uses gold to find minimum switches; inaccessible in deployment. Costs for programs conservatively include model-token equivalents of CPU query and answer.")
    atomic(out/"VERIFIED.json",data)
    print(json.dumps({k:v for k,v in data.items() if k not in ("receipts","scope")}))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
