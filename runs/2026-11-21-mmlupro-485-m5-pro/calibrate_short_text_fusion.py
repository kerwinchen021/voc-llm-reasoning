"""Fit source-only reliability weights for the three inexpensive observed signals."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from fuse_short_entry_answers import prepare_fusion,summarize
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from route_before_native_checkpoint import dataset


def prepare(root):
    a,f=prepare_fusion(root);allrows=dataset(root)
    for group,rs in a.items():
        incl={(r["id"],r["seed"]):r["esub"]+2 for r in allrows[group]}
        for r in rs:
            r["gen"]=int(r["menu"][3,1])+2
            r["total"]=int(r["menu"][3,2])+incl[r["key"],r["seed"]]
            r["cheap_x"]=r["X"][:,[0,2,3]]
    return a,f


def weight(train,reg,conditional):
    dim=6 if conditional else 3
    eye=np.ones(dim);X=np.stack([r["cheap_x"] for r in train])
    if conditional:
        switch=np.array([bool(r["x"][0]) for r in train])[:,None,None]
        X=np.concatenate([X*switch,X*(~switch)],axis=2)
    y=np.stack([r["target"] for r in train])
    def fun(w):
        z=X@w;norm=logsumexp(z,axis=1)
        p=np.exp(z-norm[:,None]);loss=(norm-(y*z).sum(axis=1)).mean()
        penalty=reg*np.sum((w-eye)**2)/2
        grad=np.mean(((p-y)[:,:,None]*X).sum(axis=1),axis=0)+reg*(w-eye)
        return loss+penalty,grad
    opt=minimize(fun,eye,jac=True,bounds=[(0,4)]*dim,method="L-BFGS-B",options={"ftol":1e-12})
    assert opt.success,opt.message
    return opt.x


def picks(rows,w):
    return [int((r["cheap_x"]@(w if len(w)==3 else w[:3] if r["x"][0] else w[3:])).argmax()) for r in rows]


def run(root):
    a,f=prepare(root);old,new=a["fit_old"],a["fit_fresh"];train=old+new
    test=a["complement_old"]+a["complement_fresh"];ff=f["fit_old"]+f["fit_fresh"];tf=f["complement_old"]+f["complement_fresh"]
    tuning={};models={};trials=[("equal",0.)]+[(m,l) for m in ("pooled","direct") for l in (.05,.25,1.,4.)]
    for mode,reg in trials:
        def fit(rs):return np.ones(3) if mode=="equal" else weight(rs,reg,mode=="direct")
        chosen=picks(old,fit(new))+picks(new,fit(old))
        tuning[mode,reg]=summarize(train,ff,chosen)["by_seed"];models[mode,reg]=fit(train)
    def rank(k):
        ds=tuning[k].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ds),
            min(s["correct"]-s["original"] for s in ds),sum(s["correct"] for s in ds),-sum(s["gen"] for s in ds),
            int(k[0]=="equal"),k[1])
    best=max(trials,key=rank);w=models[best];result=summarize(test,tf,picks(test,w))
    ref=summarize(test,tf,picks(test,np.ones(3)));out=root/"short-option-rotation-development/mmlu-transfer"
    assert ref["by_seed"]==read(out/"FUSION_PURCHASE.json")["ablations"]["native"]
    atomic(out/"SHORT_TEXT_CALIBRATION.json",dict(independent=False,runner=hash_file(Path(__file__)),parent=hash_file(out/"FUSION_PURCHASE.json"),
        chosen=list(best),weights=w.tolist(),tuning={str(k):v for k,v in tuning.items()},result=result,equal=ref,
        scope="Short_112, two question letter scores and two excerpt letter scores on assigned short paths. Fit bounded nonnegative listwise likelihood weights with squared penalty toward equal weights, pooled or conditional on direct boxing. Select regularization and model by leaving out each whole training source. Report all purchased signals and emission, retain real non-short baseline. Equal-weight ablation was already seen on these development panels; no independent result."))
    print(best,w,[(k,s["correct"],s["gen"]) for k,s in result["by_seed"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
