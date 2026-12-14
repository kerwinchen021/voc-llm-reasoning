"""Buy native answer tokens after paying for the 128-token option readout."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from audit_option_trajectory import events, parsed
from collect_sciq_word_reviews import register
from fit_range_actions import sources
from fit_range_original_pairs import SEEDS, ROOT, folds
from measure_capped_original_tail import source
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file


def observation(question,ids,ro,decode):
    text=decode(ids);vals=list(map(parsed,options(question)));ev=events(text,vals,False)
    i=ro["choice"];matches=[e for e in ev if e[0]==i];scores=np.sort(np.asarray(ro["scores"]))
    p=np.exp(scores-scores[-1]);p/=p.sum()
    return np.r_[np.log1p(len(question)),len(ids)/128,len(vals),scores[-1],scores[-1]-scores[-2],scores[-1]-scores[0],
                 -np.sum(p*np.log(p+1.e-15)),np.log1p(len(ev)),np.log1p(len(matches)),len({e[0] for e in ev}),
                 bool(ev and ev[-1][0]==i),sum(e[2] or e[3] for e in matches),np.log1p(abs(float(vals[i])))]


def bank(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    au=read(out/"AUDIT.json");inclusion=read(out.parent/"AUDIT.json")["by_id"];questions,refs=source(root)
    forms={r["id"]:r["form"] for r in sources(root)}
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")));rows=[]
    for name,(path,h,field) in refs.items():
        base=checked_batch(path,h);cs=(base["arms"]["original"] if field=="arms" else base["arm"])["rows"]
        raw=checked_batch(out/name,au["receipts"][name])
        for c in cs:
            k=c["problem_id"];seed=c["seed"];v=au["matrix"][k][str(seed)];early=v["variants"]["initial128.0"]
            late=v["variants"]["initial128.160"];ro=raw["rows"][k]["initial128"]["results"]["0"]["readout"]
            paid=[late[0],late[1]+ro["generated"],late[2]+ro["generated"]+ro["submitted"]]
            ids=c["original_state"]["reasoning"][:128];q=questions[k]
            x=observation(q["question"],ids,ro,lambda z:tok.decode(z,skip_special_tokens=True))
            rows.append(dict(id=k,seed=seed,form="length" if forms[k] in ("customary","metric") else forms[k],
                      weight=1/inclusion[k]["inclusion"] if k in inclusion else 1.,x=x,margin=ro["margin"],
                      outcomes=[early,paid,late],base=v["original"]))
    return rows


def fit(rows):
    ids=sorted({r["id"] for r in rows});weights={r["id"]:r["weight"] for r in rows};w=np.array([weights[k] for k in ids])
    idx=[ids.index(r["id"]) for r in rows];x=np.stack([r["x"] for r in rows])
    scale=StandardScaler().fit(x,sample_weight=w[idx]);x=np.clip(scale.transform(x),-4,4)
    a=np.array([r["outcomes"] for r in rows],float);y=a[:,1]-a[:,0];y[:,1:]/=1024
    heads=[];bias=[]
    for j in range(5):
        ct=np.bincount(np.random.default_rng(7001+j).choice(len(ids),len(ids),p=w/w.sum(),replace=True),minlength=len(ids))
        m=Ridge(alpha=20.).fit(x,y,sample_weight=ct[idx]/2);heads.append(m.coef_.tolist());bias.append(m.intercept_.tolist())
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads,bias=bias)


def score(model,x):
    z=np.clip((np.asarray(x)-model["mean"])/model["scale"],-4,4)
    return z@np.mean(model["heads"],axis=0).T+np.mean(model["bias"],axis=0)


def action(name,margin,forecast):
    if name=="direct":return 0
    if name=="always_native":return 2
    mode,v=name.split("/");v=float(v)
    return int(margin<v if mode=="margin" else forecast[0]>v*forecast[1])


def totals(rows,choices,weighted):
    a=np.zeros((2,3));o=np.zeros((2,3))
    for r,use in zip(rows,choices,strict=True):
        i=SEEDS.index(r["seed"]);w=r["weight"] if weighted else 1
        a[i]+=w*np.array(r["outcomes"][use]);o[i]+=w*np.array(r["base"])
    return a,o


def select(rows):
    cv=folds(rows,4);p=np.zeros((len(rows),3))
    for j in range(4):
        ix=[i for i,r in enumerate(rows) if cv[r["id"]]==j]
        p[ix]=score(fit([r for r in rows if cv[r["id"]]!=j]),[rows[i]["x"] for i in ix])
    grid={}
    for name in ["direct","always_native","margin/0.15","margin/0.4","margin/1","margin/2","q/0.1","q/0.5","q/1","q/2"]:
        use=[action(name,r["margin"],z) for r,z in zip(rows,p,strict=True)]
        gains=[];budgets=[];all_stats=[]
        for weighted in (False,True):
            a,o=totals(rows,use,weighted);n=sum(r["weight"] if weighted else 1 for r in rows)/2
            gains.extend((100*(a[:,0]-o[:,0])/n).tolist());budgets.extend((2*a[:,1]/o[:,1]-1).tolist());budgets.extend((a[:,2]/o[:,2]-1).tolist())
            all_stats.append(a.tolist())
        grid[name]=dict(rank=[-max([0.]+budgets),min(gains),float(np.mean(gains)),-sum(np.asarray(all_stats[0])[:,1])],
                        sample=all_stats[0],weighted=all_stats[1],buys=sum(v!=0 for v in use))
    return dict(name=max(grid,key=lambda k:grid[k]["rank"]),model=fit(rows),grid=grid)


def apply(f,rows):
    return [action(f["name"],r["margin"],z) for r,z in zip(rows,score(f["model"],[r["x"] for r in rows]),strict=True)]


def run(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail";rows=bank(root)
    decisions={};all_rows=[];all_use=[];by_form={}
    for key in sorted({r["form"] for r in rows}):
        m=select([r for r in rows if r["form"]!=key]);test=[r for r in rows if r["form"]==key]
        use=apply(m,test);decisions[key]=m["name"];a,o=totals(test,use,False)
        by_form[key]=dict(n=len(test)//2,candidate=a.tolist(),original=o.tolist())
        all_rows.extend(test);all_use.extend(use)
    selected=select(rows);a,o=totals(all_rows,all_use,False)
    register(out/"PURCHASE_FROZEN.json",dict(runner=hash_file(Path(__file__)),source=hash_file(out/"AUDIT.json"),policy=selected,
        held_forms=decisions,by_form=by_form,cross_source=dict(candidate=a.tolist(),original=o.tolist()),ids=sorted({r["id"] for r in rows}),
        scope="Freeze before prospective and ARC runs. Direct numeric read at native128, compare buying 160 answer tokens to stopping. Charge early read even if discarded except for the constant always-native arm, where it is never requested. Natural EOS or complete box is returned; other paths pay for a second numerical read. Cross-fit by question, leave complete source form out of price and policy selection. Both actual sample and design-weighted per-seed generation and total ceilings enter selection."))
    print("selected",selected["name"],selected["grid"][selected["name"]],"outer",decisions,a,o)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
