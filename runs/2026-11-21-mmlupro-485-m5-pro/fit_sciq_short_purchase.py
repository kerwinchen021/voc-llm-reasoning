"""Train a question-disjoint buy/adopt policy on SciQ; transfer it unchanged to ARC-Challenge."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from combine_native_rotation_evidence import centered
from fuse_short_entry_answers import aligned
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer

SEEDS=(103303,103307)


def case(k,seed,batch,e,s,gold,grader,weights,vocab,original=None):
    n=e["native"];ds=e["entry"];q=n["state"]["question"];vals=options(q)
    ei=vals.index(e["answer"].split(r"\boxed{")[-1].rstrip("}")) if "answer" in e else vals.index(e["value"])
    si=s["choice"];d=s["short"];short=np.eye(4)[d["choice"]] if d["scores"] is None else centered(d["scores"])
    ew=weights[:3] if d["scores"] is None else weights[3:];es=aligned(s["reads"][:2])
    final=ew[0]*short+ew[1]*es
    if ew[2]:final+=ew[2]*aligned(s["reads"][2:])
    assert final.argmax()==si
    raw=np.array(n["readout"]["scores"]);a=aligned(ds[:2])
    def feats(x,i):return [x[i]-x.mean(),np.diff(np.sort(x)[-2:])[0],int(x.argmax()==i)]
    pre=np.r_[feats(raw,ei),feats(a,ei),len(n["state"]["reasoning"])/256,int(n["forced"]),
              ds[0]["choice"]==ds[1]["choice"],len(q)/500]
    post=np.r_[pre,feats(final,si),final[si]-final[ei],short[si]-short[ei],
               raw[si]-raw[ei],a[si]-a[ei],d["scores"] is None,d["draft_generated"]/112]
    eh=int(grade_answer(r"\boxed{"+vals[ei]+"}",gold,grader).correct);sh=int(grade_answer(s["answer"],gold,grader).correct)
    bound=112+4+2*max(len(vocab.encode(v+"}",add_special_tokens=False).ids) for v in vals)
    assert s["gen"]<=bound
    return dict(id=k,seed=seed,batch=batch,early=eh,short=sh,disagree=ei!=si,pre=pre,post=post,bound=bound,
        gen=e["gen"],total=e["total"],extra=s["gen"],extra_total=s["gen"]+s["sub"],original=original)


def data(root):
    f=root/"short-option-rotation-development";p=f/"mmlu-transfer";src=p/"science-training/sciq"
    train=[];test=[];w=np.array(read(p/"SHORT_TEXT_CALIBRATION.json")["weights"])
    v=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    import json
    qs={q["id"]:q for q in map(json.loads,(src/"train.jsonl").read_text().splitlines())}
    audit=read(src/"paired/AUDIT.json")
    for name,h in audit["receipts"].items():
        block=checked_batch(src/name,h);batch,seed=map(int,Path(name).stem.split("-"))
        for k,e in block["arms"]["early"]["rows"].items():
            z=case(k,seed,batch,e,block["arms"]["short"]["rows"][k],qs[k]["answer"],qs[k]["grader"],w,v)
            expected=audit["outcomes"][f"{k}/{seed}"];assert (z["early"],z["short"])==(expected["early"],expected["short"])
            train.append(z)
    ar=read(p/"arc-all-short/AUDIT.json");ec=read(f/"live-complete/AUDIT.json");ps=prepare(root)[0]["ARC-Challenge"]
    for n,h in ec["receipts"].items():
        path=Path(n);block=checked_batch(f/n,h);sh=checked_batch(p/"arc-all-short"/path.name,ar["receipts"][path.name])
        batch,seed=map(int,path.stem.split("-")[-2:])
        for e,(q,_,c) in zip(block["rows"],ps[path.name],strict=True):
            k=q["id"];assert k==e["id"]==c["problem_id"]
            test.append(case(k,seed,batch,e,sh["rows"][k],q["answer"],q["grader"],w,v,
                             [int(c["correct"]),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]]))
    assert len(train)==120 and len(test)==46 and {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
    return train,test


def folds(rs,n):
    ks=sorted({r["id"] for r in rs},key=lambda k:sha256(("science-purchase-fold/"+k).encode()).digest())
    return {k:i%n for i,k in enumerate(ks)}


def adoption(train,test):
    decisive=[r for r in train if r["early"]!=r["short"]]
    y=[r["short"] for r in decisive]
    if len(set(y))<2:return np.full(len(test),(sum(y)+1)/(len(y)+2))
    X=np.stack([r["post"] for r in decisive]);z=np.stack([r["post"] for r in test])
    sc=StandardScaler().fit(X);model=LogisticRegression(C=.1,max_iter=300).fit(sc.transform(X),y)
    return model.predict_proba(sc.transform(z))[:,1]


def predict(train,test,mode):
    if mode=="adopt":
        inner=folds(train,4);oof=np.zeros(len(train))
        for fold in range(4):
            ii=[i for i,r in enumerate(train) if inner[r["id"]]==fold]
            oof[ii]=adoption([r for r in train if inner[r["id"]]!=fold],[train[i] for i in ii])
        post=adoption(train,test)
    else:oof=np.ones(len(train));post=np.ones(len(test))
    x=np.stack([r["pre"] for r in train]);z=np.stack([r["pre"] for r in test])
    y=np.array([((r["short"]-r["early"])*int(o>.5),r["extra"]/1024.) for r,o in zip(train,oof)])
    ids=np.unique([r["id"] for r in train]);heads=[]
    for n in range(5):
        count=Counter(np.random.default_rng(7001+n).choice(ids,len(ids),replace=True));w=np.array([count[r["id"]]/2 for r in train])
        sc=StandardScaler().fit(x,sample_weight=w)
        m=Ridge(alpha=12).fit(sc.transform(x),y,sample_weight=w);heads.append(m.predict(sc.transform(z)))
    return np.column_stack([np.mean(heads,axis=0),post])


def deploy(rows,pred,margin):
    # Reserve a fixed 16 generated tokens per incoming question for optional
    # retries. Carry unused credit across batches within each seed.
    byseed=defaultdict(lambda:defaultdict(list))
    for r,p in zip(rows,pred,strict=True):byseed[r["seed"]][r["batch"]].append((r,p))
    output={};decisions={}
    for seed,bs in byseed.items():
        s=Counter();credit=0
        for b,rr in sorted(bs.items()):
            credit+=len(rr)*16
            for r,(gain,cost,post) in sorted(rr,key=lambda pair:(-(pair[1][0]-.1*max(0.,pair[1][1])),pair[0]["id"])):
                buy=bool(gain-.1*max(0.,cost)>margin and credit>=r["bound"])
                if buy:credit-=r["extra"]
                accept=bool(buy and post>.5);correct=r["short"] if accept else r["early"]
                s.update(n=1,correct=correct,early=r["early"],gen=r["gen"]+buy*r["extra"],total=r["total"]+buy*r["extra_total"],
                    extra=buy*r["extra"],purchases=int(buy),accepted=int(accept and r["disagree"]),fix=int(correct>r["early"]),spoil=int(correct<r["early"]))
                if r["original"] is not None:
                    z=r["original"];s.update(original=z[0],original_gen=z[1],original_total=z[2])
                decisions[f'{r["id"]}/{seed}']=[buy,accept,correct,float(gain),float(cost),float(post)]
        assert credit>=0 and s["extra"]<=s["n"]*16
        output[seed]=s
    return dict(by_seed=output,decisions=decisions)


def run(root):
    train,test=data(root);f=folds(train,5);trials={}
    for mode in ("direct","adopt"):
        pred=np.zeros((len(train),3))
        for fold in range(5):
            ii=[i for i,r in enumerate(train) if f[r["id"]]==fold]
            pred[ii]=predict([r for r in train if f[r["id"]]!=fold],[train[i] for i in ii],mode)
        for m in (0.,.05,.125,.25,.5,10.):trials[mode,m]=deploy(train,pred,m)["by_seed"]
    def rank(k):
        ss=trials[k].values();return (min(s["correct"]-s["early"] for s in ss),sum(s["correct"] for s in ss),-sum(s["extra"] for s in ss))
    best=max(trials,key=rank);mode,margin=best;result=deploy(test,predict(train,test,mode),margin)
    p=root/"short-option-rotation-development/mmlu-transfer"
    atomic(p/"SCIENCE_SHORT_TRANSFER.json",dict(independent=False,runner=hash_file(Path(__file__)),training=hash_file(p/"science-training/sciq/paired/AUDIT.json"),
        target=hash_file(p/"arc-all-short/AUDIT.json"),early_target=hash_file(p.parent/"live-complete/AUDIT.json"),folds=f,config=list(best),
        source_cv={str(k):v for k,v in trials.items()},result=result,wall_seconds=None,
        scope="Both seeds grouped by question in all folds. Compare always adopting a bought short answer to a nested-trained post-purchase adoption model. Pre-purchase input has only already-paid early scores and prompt features. Charge duplicate readouts. A 16-token per-question incremental envelope was designed after prior ARC development budget observations; carry across arriving batches, require worst-case short action charge in hand, deduct actual cost. Rank on SciQ source CV only. ARC remains development; no independent release."))
    print(best,trials[best],result["by_seed"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
