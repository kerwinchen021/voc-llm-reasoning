"""Test the MMLU short-text action only as a purchased correction to native early answers."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from calibrate_short_text_fusion import prepare,picks
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from route_before_native_checkpoint import dataset


def features(native,draws):
    sc=np.sort(native["scores"]);es=np.array([np.diff(np.sort(d["logits"])[-2:])[0] for d in draws[:2]])
    return np.array([sc[-1]-sc[-2],sc[-1]-sc[0],es.mean(),float(draws[0]["choice"]==draws[1]["choice"]),sum(d["submitted"] for d in draws[:2])/512])


def predict(train,test):
    x=np.stack([r["x"] for r in train]);z=np.stack([r["x"] for r in test])
    y=np.array([[r["short"][0]-r["early"][0],r["short"][1]/1024] for r in train]);ids=np.unique([r["id"] for r in train]);out=[]
    for j in range(5):
        ct=Counter(np.random.default_rng(7410+j).choice(ids,len(ids),replace=True));w=[ct[r["id"]]/2 for r in train]
        sc=StandardScaler().fit(x,sample_weight=w);rg=Ridge(alpha=12).fit(sc.transform(x),y,sample_weight=w)
        out.append(rg.predict(sc.transform(z)))
    return np.mean(out,axis=0)


def measure(rs,purchase):
    stats={}
    for r,buy in zip(rs,purchase,strict=True):
        h,g,t=r["early"];hs,gs,ts=r["short"]
        row=stats.setdefault(f'{r["group"]}/{r["seed"]}',Counter())
        row.update(n=1,correct=int(hs if buy else h),early=int(h),gen=int(g+buy*gs),total=int(t+buy*ts),
                   original=int(r["ref"][0]),original_gen=int(r["ref"][1]),original_total=int(r["ref"][2]),bought=int(buy))
    return stats


def run(root):
    folder=root/"short-option-rotation-development";p=folder/"mmlu-transfer"
    raw=dataset(root);a,_=prepare(root);raw_read={}
    for n,h in read(folder/"MATCHED_NATIVE_TRANSFER.json")["receipts"].items():
        if n.startswith("source-"):
            for r in checked_batch(folder/"matched-prefixes"/n,h)["rows"]:raw_read[r["id"],r["seed"]]=r["readout"]
    w=np.array(read(p/"SHORT_TEXT_CALIBRATION.json")["weights"])
    from calibrate_short_text_fusion import weight
    def make(group,w):
        by={(r["id"],r["seed"]):r for r in raw[group]};rows=[]
        for r,i in zip(a[group],picks(a[group],w),strict=True):
            k,s=r["key"],r["seed"];orig=by[k,s];direct=r["x"][0];skip=2*int(direct);extra=0
            if skip:
                # The excerpt is unused when its weight is exactly zero. A
                # crossfit may assign it positive weight; both cases are handled.
                skip=2*int(len(w)==6 and w[2]==0)
                extra=(r["menu"][3,2]-r["menu"][0,2]) if skip else 0
            rows.append(dict(id=k,seed=s,group=group,x=features(raw_read[k,s],orig["draws"]),early=orig["menu"][0],ref=r["ref"],
                short=[int(r["target"][i]),r["gen"]+r["emit"][i]-skip,r["total"]+r["emit"][i]-extra]))
        return rows
    keys=("fit_old","fit_fresh");training=[make(k,w) for k in keys];cross=[];val=[]
    for target,source in (keys,keys[::-1]):
        weights=weight(a[source],.25,True);src=make(source,weights);test=make(target,weights)
        cross.extend(predict(src,test));val.extend(test)
    probs=np.array(cross);prices=(0.,.125,.25,.5,1.,2.,4.,100.)
    tune={p0:measure(val,probs[:,0]>p0*np.maximum(0.,probs[:,1])) for p0 in prices}
    def rank(k):
        ds=tune[k].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ds),min(s["correct"]-s["original"] for s in ds),
                sum(s["correct"] for s in ds),-sum(s["gen"] for s in ds))
    best=max(prices,key=rank)
    ar=read(p/"arc-all-short/AUDIT.json");prior=read(folder/"live-complete/AUDIT.json")
    refs={ (r["id"],r["seed"]):r for r in raw["ARC"]};rs=[]
    for n,h in prior["receipts"].items():
        b=checked_batch(folder/n,h);filename=Path(n).name;short=checked_batch(p/"arc-all-short"/filename,ar["receipts"][filename])
        for r in b["rows"]:
            k,s=r["id"],r["seed"];row=short["rows"][k];orig=refs[k,s];key=f"{k}/{s}"
            assert len(row["reads"])>=2 and all(x["submitted"]==y["submitted"] and x["order"]==y["order"] for x,y in zip(row["reads"][:2],r["entry"],strict=True))
            # Different packed prefill may perturb logits. Account conservatively
            # for recomputing both shared prompts on target, not assuming cache equivalence.
            rs.append(dict(id=k,seed=s,group="ARC-Challenge",x=features(r["native"]["readout"],r["entry"]),
                early=[orig["target"][r["choice"] if "choice" in r else r["chosen"]],r["gen"],r["total"]],
                ref=[orig["original"],orig["cg"],orig["ct"]],short=[ar["paired"][key]["correct"],row["gen"],row["gen"]+row["sub"]]))
    pred=predict(training[0]+training[1],rs);mask=pred[:,0]>best*np.maximum(0.,pred[:,1])
    actual=measure(rs,mask);keys=sorted({r["id"] for r in rs})
    # Only useful purchases can improve the two-seed objective. Never spend
    # on a question whose short answer fixes neither seed.
    useful=[k for k in keys if any(r["short"][0]>r["early"][0] for r in rs if r["id"]==k)]
    assert len(useful)<=15
    witnesses=[]
    for size in range(len(useful)+1):
        for picks0 in combinations(useful,size):
            stats=measure(rs,[r["id"] in picks0 for r in rs])
            if all(v["correct"]>v["original"] and 2*v["gen"]<=v["original_gen"] for v in stats.values()):
                witnesses.append(dict(ids=list(picks0),stats=stats))
        if witnesses:break
    atomic(p/"SHORT_AFTER_NATIVE.json",dict(independent=False,runner=hash_file(Path(__file__)),arc_source=hash_file(p/"arc-all-short/AUDIT.json"),
        early_source=hash_file(folder/"live-complete/AUDIT.json"),price=best,training=tune,realized=actual,selected=[r["id"]+"/"+str(r["seed"]) for r,b in zip(rs,mask) if b],
        eligible_question_count=len(useful),shortest_shared_witnesses=witnesses,wall_seconds=None,
        scope="MMLU original training halves, only questions physically assigned a short path (33 distinct). Price calibrated using source-disjoint predictions. At ARC, the 23 measured native early decisions are paid first and every acquired short action is charged in full, including duplicate deterministic entry calls. Both training and target charge the repeated full-question reads again. The shared-witness enumeration uses known labels and is diagnostic only."))
    print(best,actual,len(useful),len(witnesses))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
