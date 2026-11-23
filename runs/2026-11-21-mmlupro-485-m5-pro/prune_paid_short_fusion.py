"""Price individual readouts and test whether their removal improves fitted and transferred decisions."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

from fuse_short_entry_answers import prepare_fusion,summarize
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from route_before_native_checkpoint import dataset


def evaluate(rows,fixed,policy):
    full_text,excerpt,trigger=policy;updated=[];choices=[];calls=0
    for r in rows:
        s=r["X"][:,0].copy();g,t=map(int,r["menu"][0,1:]);eng,ent=r["entry_cost"]
        votes=[int(s.argmax())]
        if full_text:
            s+=r["X"][:,2];g+=eng;t+=ent;votes.append(int(r["X"][:,2].argmax()))
        if excerpt:
            s+=r["X"][:,3];gg,tt=r["menu"][3,1:]-r["menu"][0,1:];g+=int(gg);t+=int(tt)
            votes.append(int(r["X"][:,3].argmax()))
        margin=np.diff(np.sort(s)[-2:])[0]
        need=(trigger=="always" or (trigger=="different" and len(set(votes))>1)
              or (trigger=="low_margin" and margin<=1) or (trigger=="unboxed" and not r["x"][0]))
        if need:
            s+=r["X"][:,1];gg,tt=r["menu"][2,1:]-r["menu"][0,1:]
            g+=int(gg)-eng;t+=int(tt)-ent;calls+=1
        choices.append(int(s.argmax()));updated.append(dict(r,gen=g,total=t))
    return dict(**summarize(updated,fixed,choices),native_calls=calls)


def rank(item):
    ds=item["by_seed"].values()
    return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ds),min(s["correct"]-s["original"] for s in ds),
            sum(s["correct"] for s in ds),-sum(s["total"] for s in ds))


def run(root):
    active,fixed=prepare_fusion(root);raw=dataset(root)
    for g,rs in active.items():
        costs={(r["id"],r["seed"]):(2,r["esub"]+2) for r in raw[g]}
        for r in rs:r["entry_cost"]=costs[r["key"],r["seed"]]
    train=active["fit_old"]+active["fit_fresh"];f=fixed["fit_old"]+fixed["fit_fresh"]
    test=active["complement_old"]+active["complement_fresh"];z=fixed["complement_old"]+fixed["complement_fresh"]
    configs=list(product((False,True),(False,True),("never","always","different","low_margin","unboxed")))
    validation={str(c):evaluate(train,f,c)["by_seed"] for c in configs}
    chosen=max(configs,key=lambda c:rank(dict(by_seed=validation[str(c)])))
    fixed_choice=max((c for c in configs if c[2] in ("always","never")),key=lambda c:rank(dict(by_seed=validation[str(c)])))
    result=evaluate(test,z,chosen);ordinary=evaluate(test,z,fixed_choice);all_on=evaluate(test,z,(True,True,"always"))
    out=root/"short-option-rotation-development/mmlu-transfer";parent=read(out/"PAID_SHORT_FUSION.json")
    assert all_on["by_seed"]==parent["outcomes"]["scores"]["by_seed"] and all_on["choices"]==parent["outcomes"]["scores"]["choices"]
    losses={}
    for omit,c in (("excerpt",(True,False,"always")),("full_text",(False,True,"always")),
                   ("native",(True,True,"never")),("short_only",(False,False,"never"))):
        losses[omit]=evaluate(test,z,c)["by_seed"]
    atomic(out/"FUSION_PURCHASE.json",dict(independent=False,runner=hash_file(Path(__file__)),parent=hash_file(out/"PAID_SHORT_FUSION.json"),
        chosen=list(chosen),fixed=list(fixed_choice),source_validation=validation,result=result,fixed_result=ordinary,ablations=losses,
        scope="Pay short answer first. Optionally buy prompt-only two-letter and/or excerpt two-letter evidence; only then decide whether to acquire native numeric early readout. Each signal adds its observed generated and submitted cost. Every selected output is charged additionally. Same old/fresh training groups select by worst cross-group seed accuracy gain subject to individual half-cost budgets. Conditional rules see only already-paid observations. No new full-policy wall time."))
    print(chosen,fixed_choice,[(k,s["correct"],s["gen"],s["total"]) for k,s in result["by_seed"].items()])
    print([(k,[(s["correct"],s["gen"]) for s in ds.values()]) for k,ds in losses.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
