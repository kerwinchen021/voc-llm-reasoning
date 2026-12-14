"""Test a last Original70 purchase using the disagreement of four already-paid signals."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_after_short_entry import attainable
from fuse_short_entry_answers import prepare_fusion,summarize
from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS


def get_full(root):
    rows={};directory=root/"mmlu-author-dev-direct-short-fallback";old=read(directory/"AUDIT.json")
    for group,panel in zip(("old","fresh"),PANELS):
        source=root/panel;questions={q["id"]:q["question"] for q in map(json.loads,(source/"cohort.jsonl").read_text().splitlines())}
        for n,h in read(source/"metal/manifest.json")["receipts"].items():
            b=checked_batch(source/"metal/batches"/n,h);arm=b["arms"]["original70"]
            extra=None
            if group=="fresh":extra=b["arms"]["direct_box_fallback"]["fallback"]
            elif n in old["receipts"]:
                captured=checked_batch(directory/"batches"/n,old["receipts"][n]);assert captured["source"]==h
                extra=captured["original"]
            for r in arm["rows"]+(extra["rows"] if extra else []):
                k=r["problem_id"];offered=options(questions[k])
                answer=proposal((r["raw"].get("answer") or {}).get("text",""),offered)
                rows[k,r["seed"]]=dict(i=offered.index(answer) if answer in offered else -1,hit=int(r["correct"]),
                    gen=r["output_tokens"],total=r["output_tokens"]+r["input_tokens_submitted"])
    return rows


def setup(root):
    a,f=prepare_fusion(root);full=get_full(root)
    parent=read(root/"short-option-rotation-development/mmlu-transfer/PAID_SHORT_FUSION.json")
    assert parent["chosen"]=="scores"
    for g,rs in a.items():
        for r in rs:
            X=r["X"];sc=X[:,:4].sum(axis=1);i=sc.argmax()
            if g.startswith("complement"):
                assert parent["outcomes"]["scores"]["choices"][f'{r["key"]}/{r["seed"]}']==i
            h=int(r["target"][i]);v=full[r["key"],r["seed"]];j=v["i"]
            assert (int(r["target"][j]) if j>=0 else 0)==v["hit"]
            r["choice"]=int(i)
            r["features"]=np.r_[np.diff(np.sort(sc)),X[i,:4],X[:,8].max(),r["x"][:5]]
            r["performance"]={}
            for rule in ("valid","supported","vote"):
                candidate=i
                if j>=0:
                    if rule=="valid" or (rule=="supported" and X[j,8]>=1):candidate=j
                    elif rule=="vote":candidate=int((sc+np.eye(4)[j]*2).argmax())
                improved=int(r["target"][candidate])
                # Fused answer is already charged and retained for the no-retry
                # branch. A changed final selection is charged again.
                emit=r["emit"][candidate] if candidate!=i else 0
                r["performance"][rule]=[improved-h,v["gen"]+emit,v["total"]+emit]
    return a,f


def forecast(tr,te,rule):
    x=np.stack([r["features"] for r in tr]);z=np.stack([r["features"] for r in te])
    y=np.array([r["performance"][rule][:2] for r in tr],float);y[:,1]/=1024
    ids=np.unique([r["key"] for r in tr]);out=[]
    for n in range(5):
        ct=Counter(np.random.default_rng(1050+n).choice(ids,len(ids),replace=True));w=[ct[r["key"]]/2 for r in tr]
        sc=StandardScaler().fit(x,sample_weight=w);reg=Ridge(alpha=12.).fit(sc.transform(x),y,sample_weight=w)
        out.append(reg.predict(sc.transform(z)))
    return np.mean(out,axis=0)


def evaluate(rs,f,p,rule,price):
    result=summarize(rs,f,[r["choice"] for r in rs]);result.pop("choices")
    purchased=[]
    for r,(g,c) in zip(rs,p,strict=True):
        if g<=price*max(c,0.):continue
        h,g,t=r["performance"][rule];s=result["by_seed"][f'{r["group"]}/{r["seed"]}']
        s.update(correct=h,gen=g,total=t,retries=1,fix=int(h>0),spoil=int(h<0));purchased.append([r["key"],r["seed"]])
    return dict(**result,purchased=purchased)


def run(root):
    a,f=setup(root);old,new=a["fit_old"],a["fit_fresh"];train=old+new;test=a["complement_old"]+a["complement_fresh"]
    rules=("valid","supported","vote");prices=(0.,.125,.25,.5,1.,2.,10.)
    trials={};test_by_rule={}
    for rule in rules:
        z=np.concatenate([forecast(new,old,rule),forecast(old,new,rule)])
        for price in prices:
            trials[rule,price]=evaluate(train,f["fit_old"]+f["fit_fresh"],z,rule,price)["by_seed"]
    def rank(k):
        ss=trials[k].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),min(s["correct"]-s["original"] for s in ss),
                sum(s["correct"] for s in ss),-sum(s["gen"] for s in ss))
    for rule in rules:
        k=max((k for k in trials if k[0]==rule),key=rank)
        test_by_rule[rule]=dict(price=k[1],result=evaluate(test,f["complement_old"]+f["complement_fresh"],
                                  forecast(train,test,rule),rule,k[1]))
    best=max(trials,key=rank)
    limits={}
    for group in ("complement_old","complement_fresh"):
        rs=[]
        for r in a[group]:
            i=r["choice"];base=np.array([int(r["target"][i]),r["gen"]+r["emit"][i],r["total"]+r["emit"][i]])
            rs.append({**r,"menu":np.stack([base]+[base+r["performance"][rule] for rule in rules])})
        limits[group]=attainable(rs,f[group])
    out=root/"short-option-rotation-development/mmlu-transfer"
    atomic(out/"FUSED_RETRY.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(out/"PAID_SHORT_FUSION.json"),
        tuning={str(k):v for k,v in trials.items()},chosen=list(best),outcomes=test_by_rule,shared_hindsight=limits,wall_seconds=None,
        scope="Condition the extra Original70 purchase on already paid short, early native and excerpt evidence. Valid, supported, and weighted-vote adoption rules observe the retry result only after paying. Changed answer emissions are charged. Both seeds share each question's source fold. Counterfactual Original70 outside the original direct trigger comes from its physical full-batch run; mixed-policy wall is unmeasured."))
    print(best,[(k,v["price"],[(n,s["correct"],s["gen"],s["retries"]) for n,s in v["result"]["by_seed"].items()]) for k,v in test_by_rule.items()],limits.keys())


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
