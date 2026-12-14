"""Estimate selective native or full-Q purchases after the three cheap reads have been paid."""
from pathlib import Path
import sys

import numpy as np
from calibrate_short_text_fusion import prepare,weight
from fit_after_short_entry import attainable,forecast,stats
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from retry_fused_short_answers import get_full


def make(rs,w,raw):
    rows=[]
    for r in rs:
        k=r["key"];seed=r["seed"];X=r["cheap_x"];ww=w if len(w)==3 else w[:3] if r["x"][0] else w[3:]
        sc=X@ww;i=int(sc.argmax());emit=r["emit"];hit=r["target"]
        # Original menu 2 includes short + numeric native + both entry prompts.
        # Cheap menu already pays for short and both sets of entry prompts.
        native_gen=int(r["menu"][2,1]-r["menu"][0,1]-2)
        entry_t=r["total"]-r["menu"][3,2]
        native_total=int(r["menu"][2,2]-r["menu"][0,2]-entry_t)
        orig=raw[k,seed];j=orig["i"];base=np.array([int(hit[i]),r["gen"]+emit[i],r["total"]+emit[i]])
        fused=int((sc+r["X"][:,1]).argmax());native_choice=int(r["X"][:,1].argmax())
        def buy(new,g,t):
            if new<0:new=i
            e=emit[new] if new!=i else 0
            return np.array([int(hit[new]),base[1]+g+e,base[2]+t+e])
        vals=np.stack([base,buy(fused,native_gen,native_total),buy(native_choice,native_gen,native_total),
                       buy(j,orig["gen"],orig["total"])])
        z=np.r_[np.diff(np.sort(sc)),X[i],X.argmax(axis=0)==i,r["x"][:5]]
        rows.append(dict(r,x=z,menu=vals,baseline=0))
    return rows


def crossfold(a,b,mode,reg,full):
    # Outcome heads must see the same scoring recipe on their own source and
    # the validation source. Fit the option weights only on the training side.
    w=weight(a,reg,mode=="direct") if mode!="equal" else np.ones(3)
    source=make(a,w,full);test=make(b,w,full)
    return test,forecast(source,test)


def run(root):
    a,f=prepare(root);full=get_full(root)
    p=root/"short-option-rotation-development/mmlu-transfer";parent=read(p/"SHORT_TEXT_CALIBRATION.json")
    mode,reg=parent["chosen"];old,new=a["fit_old"],a["fit_fresh"]
    va,pa=crossfold(new,old,mode,reg,full);vb,pb=crossfold(old,new,mode,reg,full)
    train=va+vb;pred=np.concatenate([pa,pb]);trials={}
    for price in (0.,.125,.25,.5,1.,2.,4.):
        for margin in (0.,.05,.125,.25,.5,10.):
            trials[price,margin]=stats(train,f["fit_old"]+f["fit_fresh"],pred,price,margin)["by_seed"]
    def rank(k):
        ds=trials[k].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ds),min(s["correct"]-s["original"] for s in ds),
                sum(s["correct"] for s in ds),-sum(s["gen"] for s in ds))
    best=max(trials,key=rank);w=np.array(parent["weights"])
    source=make(old+new,w,full);rs={g:make(a[g],w,full) for g in ("complement_old","complement_fresh")}
    test=rs["complement_old"]+rs["complement_fresh"]
    result=stats(test,f["complement_old"]+f["complement_fresh"],forecast(source,test),*best)
    for k,s in result["by_seed"].items():
        orig=parent["result"]["by_seed"][k];assert s["base"]==orig["correct"] and s["base_gen"]==orig["gen"]
    limit={g:attainable(rows,f[g]) for g,rows in rs.items()}
    atomic(p/"CALIBRATED_SHORT_RETRY.json",dict(independent=False,runner=hash_file(Path(__file__)),
        source=hash_file(p/"SHORT_TEXT_CALIBRATION.json"),selected=list(best),tuning={str(k):v for k,v in trials.items()},
        result=result,hindsight=limit,wall_seconds=None,
        scope="After paying for short answer, two question letter reads, two excerpt reads and the chosen value, retain it, buy native numeric and fuse it, buy native and adopt its argmax, or buy full Original70. Charge incremental calls and changed answer emissions. Existing actual fallback receipt reused on direct short and full-group Original70 elsewhere. No change on non-short paths. Each validation half sees option weights and retry estimates fitted only on the other half."))
    print(best,[(k,s["correct"],s["gen"],s["total"],s["changed"]) for k,s in result["by_seed"].items()])
    print([(k,v.get("stats")) for k,v in limit.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
