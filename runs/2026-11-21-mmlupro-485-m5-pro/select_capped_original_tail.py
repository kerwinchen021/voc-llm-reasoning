"""Select answer budget using source-only, group-held predictions and exact branch ledgers."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from audit_option_trajectory import events, parsed
from collect_sciq_word_reviews import register
from fit_range_actions import sources
from fit_range_original_pairs import ROOT, SEEDS, folds
from fit_science_entry_q import features
from measure_capped_original_tail import FINAL_CAPS, PATHS
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file

CAPS=(32,96,160)
PRICES=(.1,.5,1.,2.)
UNIFORM=[p+"."+str(c) for p in PATHS for c in FINAL_CAPS]


def feature(question,ids,tok):
    observed=ids[:32];txt=tok.decode(observed,skip_special_tokens=True);vals=list(map(parsed,options(question)))
    es=events(txt,vals,False)
    # Four order statistics for any menu width, exactly the existing features on four choices.
    nums=np.sort(np.array([float(v) for v in vals]))
    positions=np.sign(nums)*np.log1p(np.abs(nums))
    four=np.quantile(positions,np.linspace(0.,1.,4));gaps=np.diff(four)
    prompt=np.r_[features(question)[1][:2],four,gaps,np.mean(abs(gaps-gaps.mean())),min(abs(nums)),float(min(nums)<=0)]
    return np.r_[prompt,len(observed),len(txt),len(es),len({e[0] for e in es}),
                 sum(int(e[2] or e[3]) for e in es),sum(c.isdigit() for c in txt),
                 *[int(w in txt.lower()) for w in ("answer","calculate","given","=","\\boxed","however")]]


def records(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    arch=read(out/"AUDIT.json");strata=read(out.parent/"AUDIT.json")["by_id"]
    bank={r["id"]:r for r in sources(root)};tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    # Read only persisted partial generations, not gold or longer output for predictors.
    rows=[]
    for name,h in arch["receipts"].items():
        seed=int(Path(name).stem.split("-")[-1])
        for k,arms in checked_batch(out/name,h)["rows"].items():
            q=bank[k];s=arch["matrix"][k][str(seed)];first=arms["initial128"]
            group=q["form"] if q["form"] not in ("metric","customary") else "length"
            rows.append(dict(id=k,seed=seed,form=group,x=feature(q["question"],first["ids"],tok),
                weight=1/strata[k]["inclusion"] if k in strata else 1.,variant=s["variants"],
                original=s["original"],fixed=s["fixed16"],action=s["action"]))
    return rows


def fit(rows):
    keys=sorted({r["id"] for r in rows});idx=[keys.index(r["id"]) for r in rows]
    weights={r["id"]:r["weight"] for r in rows};w=np.array([weights[k] for k in keys])
    x=np.stack([r["x"] for r in rows]);sc=StandardScaler().fit(x,sample_weight=w[idx])
    z=np.clip(sc.transform(x),-4,4)
    y=np.array([[r["variant"][f"initial128.{c}"] for c in CAPS] for r in rows],float)
    y-=y[:,:1].copy();y[:,:,1:]/=1024
    coefs=[];bs=[]
    for j in range(5):
        draws=np.random.default_rng(7001+j).choice(len(keys),len(keys),replace=True,p=w/w.sum())
        m=Ridge(alpha=20).fit(z,y.reshape(len(rows),9),sample_weight=np.bincount(draws,minlength=len(keys))[idx]/2)
        coefs.append(m.coef_.tolist());bs.append(m.intercept_.tolist())
    return dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=coefs,bias=bs)


def decision(model,rows,price):
    x=np.stack([r["x"] for r in rows]);z=np.clip((x-model["mean"])/model["scale"],-4,4)
    p=(z@np.mean(model["coef"],axis=0).T+np.mean(model["bias"],axis=0)).reshape(-1,3,3)
    return [f"initial128.{CAPS[i]}" for i in (p[:,:,0]-price*p[:,:,1]).argmax(axis=1)]


def counts(rows,choices,weighted=False):
    a=np.zeros((2,3));o=np.zeros((2,3))
    for r,key in zip(rows,choices,strict=True):
        w=r["weight"] if weighted else 1; s=SEEDS.index(r["seed"])
        a[s]+=w*np.asarray(r["variant"][key]);o[s]+=w*np.asarray(r["original"])
    return a,o


def rank(a,o):
    excess=max(0.,(2*a[:,1]/o[:,1]-1).max(),(a[:,2]/o[:,2]-1).max());d=a[:,0]-o[:,0]
    return [-float(excess),float(d.min()),float(d.sum()),-float(a[:,1].sum())]


def select(rows):
    by_fold=folds(rows,4)
    cs={p:[None]*len(rows) for p in PRICES}
    for j in range(4):
        ix=[i for i,r in enumerate(rows) if by_fold[r["id"]]==j]
        model=fit([r for r in rows if by_fold[r["id"]]!=j]);test=[rows[i] for i in ix]
        for p in PRICES:
            for i,z in zip(ix,decision(model,test,p),strict=True):cs[p][i]=z
    grid={}
    for k,picks in [(key,[key]*len(rows)) for key in UNIFORM]+[(f"adaptive-{p}",cs[p]) for p in PRICES]:
        a,o=counts(rows,picks,True);grid[k]=dict(rank=rank(a,o),estimated=a.tolist())
    best=max(grid,key=lambda k:grid[k]["rank"])
    return dict(best=best,grid=grid,model=fit(rows))


def apply(frozen,rows):
    k=frozen["best"]
    return decision(frozen["model"],rows,float(k.split("-")[1])) if k.startswith("adaptive-") else [k]*len(rows)


def controls(rows):
    bank={r["id"]:{} for r in rows}
    for r in rows:bank[r["id"]][r["seed"]]=r
    rescue=[k for k,v in bank.items() if all(r["original"][0]>r["fixed"][0] for r in v.values())]
    stable=[k for k,v in bank.items() if all(r["original"][0]==r["fixed"][0]==1 for r in v.values())]
    assert len(rescue)==6 and len(stable)>=len(rescue)
    cost=lambda k,h:sum(10*(bank[k][s]["form"]!=bank[h][s]["form"])+
               2*(bank[k][s]["action"]!=bank[h][s]["action"])+abs(np.log(bank[k][s]["original"][1]/bank[h][s]["original"][1])) for s in SEEDS)
    ii,jj=linear_sum_assignment([[cost(k,h) for h in stable] for k in rescue])
    pairs=[[rescue[i],stable[j]] for i,j in zip(ii,jj,strict=True)]
    stats={}
    for key in UNIFORM:
        stats[key]={}
        for col,name in [(0,"rescues"),(1,"stable_controls")]:
            rs=[r for r in rows if r["id"] in {q[col] for q in pairs}]
            a,o=counts(rs,[key]*len(rs))
            both=sum(all(bank[q[col]][s]["variant"][key][0] for s in SEEDS) for q in pairs)
            stats[key][name]=dict(n=6,both=int(both),candidate=a.astype(int).tolist(),original=o.astype(int).tolist())
    return pairs,stats


def run(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail";rows=records(root);cs=[];outer=[];decisions={}
    for form in sorted({r["form"] for r in rows}):
        hold=[r for r in rows if r["form"]==form];f=select([r for r in rows if r["form"]!=form])
        ch=apply(f,hold);outer.extend(hold);cs.extend(ch);decisions[form]=f["best"]
    a,o=counts(outer,cs);wa,wo=counts(outer,cs,True);pairs,matched=controls(rows)
    selected=select(rows);source=read(out/"AUDIT.json")
    register(out/"FROZEN.json",dict(runner=hash_file(Path(__file__)),training=hash_file(out/"AUDIT.json"),
        policy=selected,held_source=dict(policies=decisions,candidate=a.tolist(),original=o.tolist(),
        estimated_candidate=wa.tolist(),estimated_original=wo.tolist()),pairs=pairs,matched=matched,
        source_ids=sorted(source["matrix"]),scope="Outer complete source forms excluded from both Q fitting and inner budget selection. Inner price/constant chosen by both seed half-generation and full-token budget, then worst-seed gain. All 47 source outcomes; inverse inclusion weighting only in fitting and inner selection. Matched stable controls selected without using capped outcomes, based on form, action and original token lengths."))
    print("held source",decisions,a,o,"final",selected["best"],selected["grid"][selected["best"]],flush=True)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
