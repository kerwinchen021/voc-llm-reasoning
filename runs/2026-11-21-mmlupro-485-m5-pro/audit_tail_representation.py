"""Question-held calibration of the five literal numerical answers at a real native checkpoint."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve as linear_solve
from tokenizers import Tokenizer
from audit_archived_prefix_allocation import train_score
from audit_range_fallback import solve
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def centered(mat):
    mat=mat-mat.mean(axis=1,keepdims=True)
    return mat/np.maximum(1.e-8,np.sqrt((mat**2).sum(axis=-1).mean(axis=1,keepdims=True)))[:,:,None]


def run(root):
    parent=study_dir(root);tail=parent/"native-tail";out=tail/"hidden96";out.mkdir(exist_ok=True)
    plan=read(parent/"REGISTRATION.json");ids=plan["training"];seeds=plan["seeds"];n=len(ids)
    seal=register(out/"FIT_REGISTRATION.json",dict(code=hash_file(Path(__file__)),parent=hash_file(parent/"REGISTRATION.json"),
      collector=hash_file(Path(__file__).with_name("capture_tail_option_states.py")),penalty=8.,
      scope="Five question-grouped outer folds, both seeds together; original likelihood vs option-surface calibration vs surface plus within-question-centered suffix hidden vectors. Fixed ridge penalty 8, residual on raw softmax; fit only on other questions' correctness. Closed native answers are unchanged. Optional same-state full continuation pays the acquired read in full. Train routing with inner group-held scores, actual source budget threshold, frozen on each outer fold. Evaluate each seed's hits, generated and submitted-plus-generated, bootstrap intervals. 256 development items, no reserved transfer items, no deployment wall claims."))
    if sys.argv[-1]=="--register":return
    capture=read(out/"CAPTURE.json");receipts=read(tail/"AUDIT.json")["receipts"];ledger=read(parent/"AUDIT.json")["receipts"]
    bank={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    fixed=np.zeros((2*n,3),int);original=fixed.copy()
    observed=[];suffix=[];surface=[];hidden=[];targets=[];probs=[];bills=[];phase=[]
    for j,s in enumerate(seeds):
        for off in range(0,n,8):
            name=f"{off//8:02d}-{s}";bf=tail/(name+".json");pf=parent/(name+".json");cf=out/(name+".npz")
            assert hash_file(bf)==receipts[bf.name] and hash_file(cf)==capture["receipts"][cf.name] and hash_file(pf)==ledger[pf.name]
            batch=read(bf)["rows"];source=read(pf)["rows"];z=np.load(cf,allow_pickle=False);loc={k:i for i,k in enumerate(z["ids"].tolist())};ends=z["end"].astype(np.float32)
            for i,k in enumerate(ids[off:off+8],j*n+off):
                q=bank[k];v=batch[k]["96"];ro=v["read"];original[i]=source[k]["original"]
                opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                from voc_baseline.grading import grade_answer
                fixed[i]=[int(grade_answer(v["text"],q["answer"],q["grader"]).correct),v["gen"],v["total"]]
                if ro is None:
                    assert k not in loc;continue
                values=list(map(Fraction,opts));target=[int(a==Fraction(q["answer"])) for a in values];assert sum(target)==1
                scores=np.asarray(ro["scores"]);p=np.exp(scores-scores.max());p/=p.sum()
                observed.append(i);targets.append(target);probs.append(p)
                lens=[len(tok.encode(v+"}",add_special_tokens=False).ids) for v in opts];suffix.append(lens)
                assert lens[ro["choice"]]==ro["generated"] and p.argmax()==ro["choice"] and fixed[i,0]==target[p.argmax()]
                x=[[scores[t],p[t],lens[t]/5,np.log1p(abs(float(v)))/8,sorted(values).index(v)/4,
                     float(v.denominator!=1),float(v<0),float(v in (0,1)),*np.eye(5)[t]] for t,v in enumerate(values)]
                surface.append(x);hidden.append(ends[loc[k]]);bills.append([ro["generated"],ro["submitted"]]);phase.append(v["phase"]=="intervention")
            z.close()
    assert fixed.reshape(2,n,3).sum(axis=1).tolist()==read(tail/"AUDIT.json")["by_cap"]["96"]["totals"]
    which=np.array(observed);groups=which%n;N=len(which);target=np.array(targets);p0=np.array(probs);suffix=np.array(suffix);bills=np.array(bills)
    order=sorted(range(n),key=lambda i:sha256(("literal-source-fold/"+ids[i]).encode()).digest());fmap=np.empty(n,int);fmap[order]=np.arange(n)%5;fold=fmap[groups]
    def gram(x):
        x=centered(np.asarray(x,dtype=np.float32)).reshape(5*N,-1)
        return (x@x.T).astype(np.float64)
    ks=gram(surface);kh=ks+gram(hidden);rhs=(target-p0).ravel()
    def scores(kernel,training,testing):
        if kernel is None:return p0[testing]
        a=np.flatnonzero(np.repeat(training,5));b=np.flatnonzero(np.repeat(testing,5))
        k=kernel[np.ix_(a,a)];k.flat[::len(k)+1]+=8.
        w=linear_solve(k,rhs[a],assume_a="pos",check_finite=False)
        return p0[testing]+(kernel[np.ix_(b,a)]@w).reshape(-1,5)
    res={};quant=np.random.default_rng(103313).integers(n,size=(10000,n))
    for name,kernel in (("raw",None),("surface",ks),("hidden",kh)):
        stop=fixed.copy();actual=fixed.copy();counts=[]
        for f in range(5):
            tr=fold!=f;te=~tr;scores_oof=np.zeros_like(p0)
            scores_oof[te]=scores(kernel,tr,te)
            for inner in range(5):
                if inner!=f:scores_oof[fold==inner]=scores(kernel,tr&(fold!=inner),fold==inner)
            picked=scores_oof.argmax(axis=1);ii=np.arange(N);g=suffix[ii,picked]
            a=fixed[which].copy();a[:,0]=target[ii,picked];a[:,1:]+=(g-bills[:,0])[:,None]
            b=original[which].copy();b[:,1]+=g;b[:,2]+=g+bills[:,1]
            v=np.sort(scores_oof,axis=1);u=np.sort(p0,axis=1)
            x=np.c_[v[:,-1],v[:,-1]-v[:,-2],v[:,-1]-v[:,0],u[:,-1],u[:,-1]-u[:,-2],
                    picked!=p0.argmax(axis=1),phase,bills[:,1]/1024,a[:,1:]/1024]
            y=np.c_[b[:,0]-a[:,0],(b[:,1]-a[:,1])/1024]
            pred=train_score(x[tr],y[tr],groups[tr])(x);ranks=pred[:,0]/np.maximum(.02,pred[:,1])
            # Completed/boxed stops are fixed on both sides of the budget test.
            best=None
            for cut in np.r_[np.inf,np.unique(ranks[tr])[::-1]]:
                purchase=ranks>=cut;trial=fixed.copy();trial[which]=np.where(purchase[:,None],b,a)
                selection=fmap!=f;cost=trial.reshape(2,n,3)[:,selection].sum(axis=1);ref=original.reshape(2,n,3)[:,selection].sum(axis=1)
                excess=max(0,(cost[:,1]/(.48*ref[:,1])).max()-1,(cost[:,2]/ref[:,2]).max()-1)
                rank=(excess,-min(cost[:,0]-ref[:,0]),-sum(cost[:,0]),cost[:,1].sum())
                if best is None or rank<best[0]:best=rank,purchase
            take=best[1]&te
            stop[which[te]]=a[te];actual[which[te]]=a[te];actual[which[take]]=b[take]
            counts.append([int(np.sum(take&(which//n==j))) for j in range(2)])
        report={}
        for label,arm in (("stop",stop),("routed",actual)):
            ci=[];delta=[]
            for j in range(2):
                arr=arm.reshape(2,n,3)[j];ref=original.reshape(2,n,3)[j];base=fixed.reshape(2,n,3)[j];ca=arr[quant].sum(axis=1);co=ref[quant].sum(axis=1)
                ci.append(np.quantile(np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])],[.025,.975],axis=0).T.tolist())
                delta.append([int((arr[:,0]>base[:,0]).sum()),int((arr[:,0]<base[:,0]).sum())])
            report[label]=dict(totals=arm.reshape(2,n,3).sum(axis=1).tolist(),wins_losses_vs_fixed=delta,paired95=ci)
        res[name]=dict(arms=report,fold_continuations=counts)
    atomic(out/"FIT.json",dict(registration=seal,capture=hash_file(out/"CAPTURE.json"),open_states=N,reference=original.reshape(2,n,3).sum(axis=1).tolist(),source_only=True,results=res))
    print({k:{a:v["totals"] for a,v in d["arms"].items()} for k,d in res.items()})


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
