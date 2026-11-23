"""Learn when to stop the native trajectory using observations available at that checkpoint."""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

import numpy as np
from tokenizers import Tokenizer
from audit_allocation_extended_menu import feasible
from audit_archived_prefix_allocation import train_score
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from measure_native_tail_budget import CAPS
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_extension_submitted_tokens import native_input
from voc_baseline.data import Problem
from voc_controller.state import verification

PRICES=(0,.025,.05,.075,.1,.15,.2,.3,.45,.6,.8,1.,1.5,2.,3.,5.,10.,100.)
NUMBER=re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?![\w.]|,\d)")


def observe(row,cap,tokenizer,opts):
    state=row["original_state"];raw=row["raw"];act=raw["action"]
    cont=(raw.get("continuation") or {}).get("token_ids",[])
    # A transition into the answer call is observed only after the intervention is complete.
    kept=cont[:cap];rest=cap-len(kept)
    tail=tokenizer.decode(kept,skip_special_tokens=True)+"\n"+tokenizer.decode(raw["answer"]["token_ids"][:rest],skip_special_tokens=True)
    text=state["text"]+"\n"+tail
    values=[Fraction(v) for v in opts];mentions=[Fraction(v) for v in NUMBER.findall(text)]
    counts=sorted([mentions.count(v) for v in values],reverse=True)
    witness=verification(tail)
    return [len(state["reasoning"])/256,len(state["prompt"])/256,len(state["question"])/1024,
            *[act==a for a in ("STOP","CONTINUE","VERIFY","RESTART")],len(kept)/max(1,cap),len(tail)/1024,
            np.log1p(len(mentions)),np.log1p(len(set(mentions))),np.log1p(counts[0]),np.log1p(counts[1]),
            np.log1p(text.count("=")),np.log1p(text.count("\n")),bool(witness and witness["valid"]),
            bool(witness and Fraction(witness["computed_left"]) in values),
            any(word in tail.lower() for word in ("therefore","answer is","so the","thus")),r"\boxed{" in tail]


def simulate(price, predictions, metrics, bills, phases, paid):
    # A later choice includes all previously purchased reads. Past native generation is shared.
    n=len(metrics[0]);live=np.ones(n,bool);cost=np.zeros((n,2),int);chosen=np.full(n,len(CAPS),int)
    for j,pred in enumerate(predictions):
        quality=pred[:,:,0];budget=pred[:,:,1]
        utility=quality-price*np.maximum(budget,0)
        advance=(utility.max(axis=1)>0) & (phases[j]!="complete")
        selected=live & ~advance
        chosen[selected]=j
        if paid:cost[live & advance]+=bills[j][live & advance]
        live &= advance
    actual=metrics[chosen,np.arange(n)].copy()
    actual[:,1:]+=cost
    return actual,chosen


def run(root):
    parent=study_dir(root);out=parent/"native-tail"
    actor=read(out/"REGISTRATION.json");train=read(parent/"REGISTRATION.json")
    seal=register(out/"STOPPING_REGISTRATION.json",dict(code=hash_file(Path(__file__)),measure=hash_file(out/"REGISTRATION.json"),prices=list(PRICES),
        scope="Five source-only question-held folds, both seeds in each question fold. At 96/224/384 remaining tokens after original prefix, compare stopping against all longer measured alternatives using five bootstrap ridge estimates of same-state delta hit and additional generated cost. Continue one stage when the best predicted net gain is positive. Train price only on other folds, choose under both seeds' 48% generation and 100% total constraint; never use held outcomes for an action. No-probe features only use the visible prefix; paid alternative adds scores and pays any unused numeric read before advancing. The oracle chooses one cap per question across both seeds at entry, using labels. Retrospective trajectories, no pipeline wall assertion."))
    if sys.argv[-1]=="--register":return
    measured=read(out/"AUDIT.json");ids=train["training"];seeds=train["seeds"];n=len(ids)
    bank={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    refs={}
    for name,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        p=Path(name);assert hash_file(p)==h
        for r in read(p)["arms"]["original70"]["rows"]:
            if r["problem_id"] in bank:refs[r["problem_id"],r["seed"]]=r
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    metrics=np.zeros((4,2*n,3),int);bills=np.zeros((3,2*n,2),int);phases=np.empty((3,2*n),object)
    cheap=[[] for _ in CAPS];extra=[[] for _ in CAPS]
    for ji,s in enumerate(seeds):
        for off in range(0,n,8):
            f=out/f"{off//8:02d}-{s}.json";assert hash_file(f)==measured["receipts"][f.name];batch=read(f)
            for i,k in enumerate(ids[off:off+8],off+n*ji):
                q=bank[k];opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                p=Problem(k,q["question"],q["answer"],q["grader"]);r=refs[k,s]
                hit,g=legacy.regrade(r,p);metrics[-1,i]=[hit,g,g+native_input(r)]
                for j,c in enumerate(CAPS):
                    z=batch["rows"][k][str(c)];metrics[j,i]=[legacy.prior.short.score(p,z["text"]),z["gen"],z["total"]]
                    phases[j,i]=z["phase"];ro=z["read"]
                    if ro:bills[j,i]=[ro["generated"],ro["generated"]+ro["submitted"]]
                    score=sorted(ro["scores"]) if ro else [0.]*5
                    extra[j].append([bool(ro),score[-1],score[-1]-score[-2],score[-1]-score[0]])
                    cheap[j].append(observe(r,c,tok,opts))
    baseline=metrics[-1].reshape(2,n,3).sum(axis=1)
    assert baseline.tolist()==measured["original"]
    group=np.tile(np.arange(n),2);fold=np.empty(n,int)
    order=sorted(range(n),key=lambda i:sha256(("literal-source-fold/"+ids[i]).encode()).digest());fold[order]=np.arange(n)%5;fold=fold[group]
    oracle=feasible(metrics.reshape(4,2,n,3).transpose(2,0,1,3),[0]*n,baseline,baseline[:,0]+1)
    report={}
    for paid in (False,True):
        totals=np.zeros((2*n,3),int);purchases=np.zeros(2*n,int);folds={}
        for f in range(5):
            tr=fold!=f;te=~tr;pred=[]
            for j,c in enumerate(CAPS):
                x=np.asarray(cheap[j])
                if paid:x=np.c_[x,np.array(extra[j])]
                later=metrics[j+1:].astype(float)-metrics[j]
                if paid:
                    for a in range(len(later)):
                        later[a,:,1:]+=bills[j:j+a+1].sum(axis=0)
                y=np.stack([later[:,:,0],later[:,:,1]/1024],axis=-1).transpose(1,0,2)
                model=train_score(x[tr],y[tr].reshape(tr.sum(),-1),group[tr])
                pred.append(model(x).reshape(2*n,-1,2))
            best=None
            for price in PRICES:
                actual,ch=simulate(price,pred,metrics,bills,phases,paid)
                cost=np.array([actual[j*n:(j+1)*n][tr[j*n:(j+1)*n]].sum(axis=0) for j in range(2)])
                base=np.array([metrics[-1,j*n:(j+1)*n][tr[j*n:(j+1)*n]].sum(axis=0) for j in range(2)])
                excess=max(0.,(cost[:,1]/(.48*base[:,1])).max()-1,(cost[:,2]/base[:,2]).max()-1)
                rank=(excess,-min(cost[:,0]-base[:,0]),-cost[:,0].sum(),cost[:,1].sum())
                if best is None or rank<best[0]:best=(rank,price,actual,ch)
            _,price,actual,ch=best;totals[te]=actual[te];purchases[te]=ch[te];folds[str(f)]=price
        sums=totals.reshape(2,n,3).sum(axis=1);ix=np.random.default_rng(101989).integers(n,size=(12000,n));ci=[]
        for j in range(2):
            ca=totals.reshape(2,n,3)[j,ix].sum(axis=1);co=metrics[-1].reshape(2,n,3)[j,ix].sum(axis=1)
            ci.append(np.quantile(np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])],[.025,.975],axis=0).T.tolist())
        report["paid" if paid else "no_probe"]=dict(totals=sums.tolist(),prices=folds,paired95=ci,
          caps_by_seed=[np.bincount(v,minlength=4).tolist() for v in purchases.reshape(2,n)],
          pass_both=bool(np.all(sums[:,0]>=baseline[:,0]+1) and np.all(2*sums[:,1]<=baseline[:,1]) and np.all(sums[:,2]<=baseline[:,2])))
    atomic(out/"STOPPING.json",dict(registration=seal,measured=hash_file(out/"AUDIT.json"),source_only=True,original=baseline.tolist(),policies=report,oracle=oracle))
    print(report,oracle)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
