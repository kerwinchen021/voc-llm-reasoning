"""Fit evidence-based option selection and compare it to the paid fallback on each seed."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from combine_native_rotation_evidence import centered
from fit_passage_value_action import design, hit
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer


def collect(root):
    f=root/"short-option-rotation-development"
    folder=f/"mmlu-transfer/retrieved";audit=read(folder/"AUDIT.json");probes={}
    for n,h in audit["receipts"].items():
        d=checked_batch(folder/n,h)
        for k,v in d["records"].items():
            assert k not in probes
            probes[k]=v
    old=root/"mmlu-author-dev-direct-short-fallback";prior=read(old/"AUDIT.json")
    fitted=set(read(f/"live-smoke/MODEL.json")["training_ids"])
    groups=defaultdict(list);totals=defaultdict(Counter)
    def add(q,seed,group,answer,basehit,ctrl):
        k=q["id"];obs=probes[k];ds=obs["draws"];values=options(q["question"])
        target=np.array(hit(q))
        chosen=[i for i,v in enumerate(values) if grade_answer(answer,v,q["grader"]).correct]
        assert len(chosen)<=1 and int(target[chosen[0]] if chosen else 0)==basehit
        scores=np.stack([np.array(d["logits"])[np.argsort(d["order"])] for d in ds])
        xs=np.stack([centered(s) for s in scores]);e=design(q["question"])
        e=e if e is not None else np.zeros((4,7))
        features=np.column_stack([centered(scores.mean(axis=0)),xs.min(axis=0),xs.max(axis=0),
            np.sum(xs==xs.max(axis=1,keepdims=True),axis=0)/2,e])
        rows=groups[group]
        rows.append(dict(id=k,seed=seed,group=group,y=target,features=features,
            base_choice=chosen[0] if chosen else -1,basehit=basehit,original=ctrl))
        totals[group,seed].update(probe_gen=sum(d["generated"] for d in ds),
            probe_sub=sum(d["submitted"] for d in ds),padded_input=obs["padded_input"])
    for group,src in zip(("old","fresh"),PANELS):
        source=root/src;qs={q["id"]:q for q in map(json.loads,(source/"cohort.jsonl").read_text().splitlines())}
        for n,h in read(source/"metal/manifest.json")["receipts"].items():
            b=checked_batch(source/"metal/batches"/n,h);seed=b["seed"]
            if group=="fresh":
                cand=b["arms"]["direct_box_fallback"];aa=cand["rows"];g=cand["generated"];s=cand["submitted"]
            else:
                base=b["arms"]["fusion112"];aa=[dict(v) for v in base["rows"]];g=base["generated"];s=base["submitted"]
                if n in prior["receipts"]:
                    d=checked_batch(old/"batches"/n,prior["receipts"][n]);assert d["source"]==h
                    arm=d["original"];g+=arm["generated"];s+=arm["submitted"]
                    by={r["problem_id"]:r for r in arm["rows"]}
                    for r in aa:
                        if r["id"] in by:
                            fb=by[r["id"]];r.update(answer=(fb["raw"].get("answer") or {}).get("text",""),correct=int(fb["correct"]))
            cats={("fit_" if k in fitted else "complement_")+group for k in b["ids"]};assert len(cats)==1
            cat=cats.pop();ctrl=b["arms"]["original70"]
            totals[cat,seed].update(base_gen=g,base_total=g+s,original_gen=ctrl["generated"],
                original_total=ctrl["generated"]+ctrl["submitted"])
            for r,c in zip(aa,ctrl["rows"],strict=True):
                assert r["id"]==c["problem_id"]
                add(qs[r["id"]],seed,cat,r["answer"],int(r["correct"]),int(c["correct"]))
    arc=root/"arc-author-train-numeric-development";src=read(arc/"AUDIT.json")["panels"]["ARC-Challenge"]
    qs={q["id"]:q for q in map(json.loads,(arc/src["file"]).read_text().splitlines())}
    ref=read(f/"live-complete/VERIFIED.json")["by_seed"]
    controls=root/"arc-short-vote-development";manifest=read(controls/"AUDIT.json")
    for n,h in read(f/"live-complete/AUDIT.json")["receipts"].items():
        block=checked_batch(f/n,h);name=Path(n).name
        other=checked_batch(controls/"batches"/name,manifest["receipts"][name])["arms"]["original70"]
        for r,c in zip(block["rows"],other["rows"],strict=True):
            k=r["id"];assert k==c["problem_id"];seed=r["seed"];q=qs[k];answer=r"\boxed{"+r["value"]+"}"
            add(q,seed,"ARC",answer,int(grade_answer(answer,q["answer"],q["grader"]).correct),int(c["correct"]))
    for seed,v in ref.items():totals["ARC",int(seed)].update(base_gen=v["gen"],base_total=v["total"],
        original_gen=v["original_gen"],original_total=v["original_total"])
    return groups,totals


def model(train,test,mode):
    # One training instance per question for answer scoring, independent of seed.
    unique={r["id"]:r for r in train}
    x=np.concatenate([r["features"] for r in unique.values()]);y=np.concatenate([r["y"] for r in unique.values()])
    sc=StandardScaler().fit(x)
    fit=LogisticRegression(C=.1,max_iter=400).fit(sc.transform(x),y)
    def score(r):
        if mode=="logits":return r["features"][:,0]
        return fit.decision_function(sc.transform(r["features"]))
    def design_gate(r):
        s=score(r);i=int(s.argmax());base=r["base_choice"]
        v=np.r_[s[i],s[i]-np.sort(s)[-2],s[i]-s[base] if base>=0 else 0.,
                base<0,r["features"][i],r["features"][base] if base>=0 else np.zeros(r["features"].shape[1])]
        return v,i
    a=[];y=[];keys=[]
    for r in train:
        v,i=design_gate(r);diff=int(r["y"][i])-r["basehit"]
        if diff:a.append(v);y.append(int(diff>0));keys.append(r["id"])
    assert len(set(y))==2
    unique_ids=np.unique([r["id"] for r in train]);heads=[]
    for n in range(5):
        ct=Counter(np.random.default_rng(7327+n).choice(unique_ids,len(unique_ids),replace=True))
        w=np.array([ct[k]/2 for k in keys]);z=StandardScaler().fit(a,sample_weight=w)
        reg=LogisticRegression(C=.1,max_iter=400).fit(z.transform(a),y,sample_weight=w)
        heads.append((z,reg))
    out=[]
    for r in test:
        v,i=design_gate(r);p=np.mean([reg.predict_proba(z.transform([v]))[0,1] for z,reg in heads])
        out.append((i,p))
    return out


def evaluate(rs,outputs,th,totals):
    by=defaultdict(Counter);pred={}
    for r,(i,p) in zip(rs,outputs,strict=True):
        adopt=p>=th and i!=r["base_choice"];h=int(r["y"][i]) if adopt else r["basehit"]
        s=by[r["group"],r["seed"]];s.update(n=1,correct=h,base=r["basehit"],original=r["original"],
            always_probe=int(r["y"][i]),changed=int(adopt),fix=int(h>r["basehit"]),spoil=int(h<r["basehit"]))
        pred[f'{r["id"]}/{r["seed"]}']=[i,float(p),bool(adopt),h]
    result={}
    for k,s in by.items():
        bills=totals[k]
        s.update(bills);s["gen"]=bills["base_gen"]+bills["probe_gen"];s["total"]=bills["base_total"]+bills["probe_gen"]+bills["probe_sub"]
        result[f"{k[0]}/{k[1]}"]=s
    return dict(by_seed=result,decisions=pred)


def run(root):
    groups,totals=collect(root);a,b=groups["fit_old"],groups["fit_fresh"]
    train=a+b;test=groups["complement_old"]+groups["complement_fresh"]+groups["ARC"];trials={}
    thresholds=(0.,.4,.5,.6,.7,.8,.9,1.)
    for mode in ("logits","learned"):
        cross=model(a,b,mode);pred=model(b,a,mode)+cross
        for th in thresholds:trials[mode,th]=evaluate(train,pred,th,totals)["by_seed"]
    def rank(key):
        ss=trials[key].values()
        return (min(s["correct"]-s["original"] for s in ss),sum(s["correct"] for s in ss),
                -sum(s["changed"] for s in ss),key[1])
    key=max(trials,key=rank);mode,th=key
    result=evaluate(test,model(train,test,mode),th,totals)
    folder=root/"short-option-rotation-development/mmlu-transfer/retrieved"
    out=dict(independent=False,runner=hash_file(Path(__file__)),capture=hash_file(folder/"AUDIT.json"),
        fallback_ledger=hash_file(folder.parent/"ENTRY_PATH_PORTFOLIO.json"),mode=mode,threshold=th,
        source_validation={f"{m}/{t}":v for (m,t),v in trials.items()},result=result,wall_seconds=None,
        scope="Fully charge the fallback and two fresh instance-specific excerpt readouts per question, even if ignored; recomputing the same excerpt prediction on both seeds is charged twice. MMLU uses measured base and direct-box fallback, ARC uses the frozen measured native early policy. Five bootstrap adoption heads; select the extraction score variant and threshold only by holding out each 48-question training source. Both complement panels and ARC remain development. Wall time for this composition is unknown.")
    atomic(folder/"ADOPTION.json",out)
    print(key,[(k,[s[x] for x in ("correct","base","always_probe","original","gen","total","fix","spoil")]) for k,s in result["by_seed"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
