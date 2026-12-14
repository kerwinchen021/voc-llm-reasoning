"""Execute the frozen four-action source fit on actual routed development subbatches."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import portable_voc
from collect_sciq_word_reviews import act,bind,register,roster
from fit_science_entry_q import features,learn
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_compact_short_text_policy import cheap
from run_deferred_native_final import run_batch as long_action
from run_resume16_transfer import panels,run_batch as short_action
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def freeze(src,word):
    path=word/"action-matrix";audit=read(path/"ENTRY_Q.json");assert audit["eligible_for_development"]
    m=checked_batch(path/"MATRIX.json",audit["matrix_hash"])
    qs=list(map(json.loads,(src/"train.jsonl").read_text().splitlines()))+roster(word,"training")
    train=[dict(id=q["id"],question=q["question"],outcomes=[m["matrix"][q["id"]][s] for s in ("103303","103307")]) for q in qs]
    feats=[features(r["question"]) for r in train]
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    text=words.fit_transform([q[0] for q in feats]).toarray()
    sc=StandardScaler().fit([q[1] for q in feats])
    x=np.column_stack([sc.transform([q[1] for q in feats]),text])
    v=np.array([r["outcomes"] for r in train],dtype=float);diff=(v-v[:,:,:1,:]).mean(axis=1);diff[:,:,1:]/=1024.
    coefs=[];intercepts=[]
    for j in range(5):
        rng=np.random.default_rng(7001+j);w=np.bincount(rng.choice(len(train),len(train),replace=True),minlength=len(train))
        lm=Ridge(alpha=20.).fit(x,diff.reshape(len(train),-1),sample_weight=w)
        coefs.append(lm.coef_.tolist());intercepts.append(lm.intercept_.tolist())
    pos=np.array(coefs).mean(axis=0);ic=np.array(intercepts).mean(axis=0)
    def predict(questions):
        fs=[features(q) for q in questions]
        z=np.column_stack([sc.transform([p[1] for p in fs]),words.transform([p[0] for p in fs]).toarray()])
        out=(z@pos.T+ic).reshape(-1,4,3)
        return np.argmax(out[:,:,0]-.1*out[:,:,1],axis=1),out
    exact,raw=learn(train,train);actual,computed=predict([q["question"] for q in train])
    assert np.array_equal(exact,actual) and np.allclose(raw,computed,atol=1.e-10)
    return predict,dict(training=hash_file(path/"ENTRY_Q.json"),vocabulary=words.vocabulary_,idf=words.idf_.tolist(),mean=sc.mean_.tolist(),
        scale=sc.scale_.tolist(),heads=coefs,intercepts=intercepts,columns=m["columns"],arms=m["arms"],
        early_mean_by_seed=v[:,:,0,:].mean(axis=0).tolist()),train


def run_policy(b,v60,ps,predict,model,w):
    choices,scores=predict([p.question for p,_ in ps]);rows={}
    for a in range(4):
        group=[pair for pair,i in zip(ps,choices,strict=True) if i==a]
        if not group:continue
        if a==3:
            got,ledger=cheap(b,v60,group,w)
            for k,r in got.items():rows[k]=dict(action=a,text=r["answer"],gen=r["gen"],total=r["gen"]+r["sub"],raw=r)
            assert sum(got[k]["gen"] for k in got)==ledger["gen"]
        elif a in (1,2):
            for r in (short_action if a==1 else long_action)(b,v60.short,group,model):
                rows[r["id"]]=dict(action=a,text=r["text"],gen=r["gen"],total=r["total"],raw=r)
        else:
            for r in act(b,v60.short,group,model,0):
                k=r["id"];val=options(r["native"]["state"]["question"])[r["i"]]
                rows[k]=dict(action=a,text=r"\boxed{"+val+"}",gen=r["gen"],total=r["total"],raw=r)
    for (p,_),z in zip(ps,scores,strict=True):rows[p.id]["prediction"]=z.tolist()
    return rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,model=bind(root);src=word.parent
    out=word/"entry-q-live";out.mkdir(exist_ok=True)
    predict,frozen,train=freeze(src,word)
    source=register(out/"FROZEN.json",json.loads(json.dumps(frozen)))
    known={r["id"] for r in train}
    refs=panels(root,word);spec=read(src/"pilot/REGISTRATION.json")
    w=np.array(checked_batch(src.parent.parent/"SHORT_TEXT_CALIBRATION.json",spec["cal"])["weights"])
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),frozen=source,controls={n:v[-1] for n,v in refs.items()},
        costs=["gen","submitted_plus_generated","initialized_wall"],source_status="exposed development",q=q.sha256,
        scope="Frozen full fit, real subbatch per action, unrelated label placeholder. Start timer before prompt features and five-head ensemble prediction, stop after all selected actions and mapping to output. Precomputed mean coefficients are algebraically identical to averaging five scores. Compare actual regrouped answers to archived component replay when available."))
    b=None;hashes={};result={};details={};times={}
    # Individual component statistics to check rebatched inference on the ARC panel with all actions archived.
    f=root/"short-option-rotation-development";simple=read(f/"live-complete/AUDIT.json");ep={Path(n).name:(f/n,h) for n,h in simple["receipts"].items()}
    C=word/"arc-resume-menu";ar=read(C/"AUDIT.json");S=word/"resume16-live";sr=read(S/"AUDIT.json");A=f/"mmlu-transfer/arc-all-short";sa=read(A/"AUDIT.json")
    for name,(panel,qs,orig,seconds,dig) in refs.items():
        s=int(Path(name).stem.split("-")[-1]);fn=out/name
        assert all(v["id"] not in known for v in qs)
        if not fn.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in qs]
            t=perf_counter();rows=run_policy(b,v60,ps,predict,model,w)
            atomic(fn,dict(registration=reg,source=dig,rows=rows,wall=perf_counter()-t))
        d=read(fn);assert d["registration"]==reg and d["source"]==dig
        hashes[name]=hash_file(fn)
        time=times.setdefault((panel,s),[0.,0.]);time[0]+=seconds;time[1]+=d["wall"]
        original_actions={}
        if panel=="ARC-Challenge":
            early=checked_batch(*ep[name])["rows"];sm=checked_batch(A/name,sa["receipts"][name])["rows"]
            m16=checked_batch(S/name,sr["receipts"][name])["rows"];m64=checked_batch(C/name,ar["receipts"][name])["rows"]
            for x,y,z in zip(early,m16,m64,strict=True):
                k=x["id"];assert k==y["id"]==z["id"];sh=sm[k]
                original_actions[k]=[(r"\boxed{"+x["value"]+"}",x["gen"],x["total"]),(y["text"],y["gen"],y["total"]),
                                     (z["text"],z["gen"],z["total"]),(sh["answer"],sh["gen"],sh["gen"]+sh["sub"])]
        cnt=result.setdefault(panel,{}).setdefault(s,Counter());cells=details.setdefault(panel,{}).setdefault(s,{})
        expected,_=predict([v["question"] for v in qs])
        for i,(v,o,a) in enumerate(zip(qs,orig,expected,strict=True)):
            k=v["id"];r=d["rows"][k];assert k==o["problem_id"] and a==r["action"]
            hit=lambda t:int(grade_answer(t,v["answer"],v["grader"]).correct)
            old=hit((o["raw"].get("answer") or {}).get("text",""));new=hit(r["text"])
            cnt.update(n=1,correct=new,original=old,gen=r["gen"],total=r["total"],original_gen=o["output_tokens"],original_total=o["output_tokens"]+o["input_tokens_submitted"])
            cnt["action_"+str(a)]+=1
            if k in original_actions:
                text,g,t=original_actions[k][a];cnt.update(replay_checked=1,answer_matches=int(text==r["text"]),bill_matches=int((g,t)==(r["gen"],r["total"])))
            means=np.array(frozen["early_mean_by_seed"][(103303,103307).index(s)][1:])
            pred=means+1024*np.array(r["prediction"])[a,1:]
            cells[k]=[old,new,o["output_tokens"],r["gen"],o["output_tokens"]+o["input_tokens_submitted"],r["total"],float(pred[0]),float(pred[1])]
        print(name,flush=True)
    for panel,by_seed in result.items():
        for s,c in by_seed.items():
            m=np.array(list(details[panel][s].values()));n=len(m)
            assert n==c["n"]=={"SciQ":26,"ARC-Challenge":23,"ARC-Easy":7}[panel]
            z=m[np.random.default_rng(103313).integers(0,n,(20000,n))].sum(axis=1)
            c.update(delta_pp=100*(c["correct"]-c["original"])/n,gen_saving_pct=100*(1-c["gen"]/c["original_gen"]),
                total_saving_pct=100*(1-c["total"]/c["original_total"]),seconds=times[panel,s][1],original_seconds=times[panel,s][0])
            c["cost_wape_pct"]=(100*np.abs(m[:,[3,5]]-m[:,6:8]).sum(axis=0)/m[:,[3,5]].sum(axis=0)).tolist()
            c["paired95"]=[np.quantile(x,[.025,.975]).tolist() for x in (100*(z[:,1]-z[:,0])/n,100*(1-z[:,3]/z[:,2]),100*(1-z[:,5]/z[:,4]))]
            c["passes"]=c["correct"]>c["original"] and 2*c["gen"]<=c["original_gen"]
    atomic(out/"VERIFIED.json",dict(independent=False,registration=reg,receipts=hashes,by_panel=result,details=details,
           scope="All actual regrouped policies scored and compared to matched historical Original70. Per-question expected cost is source seed-specific mean early plus predicted paired action difference."))
    for p,ss in result.items():print(p,[(s["correct"],s["original"],s["gen"],s["gen_saving_pct"],s["total"],s["seconds"]) for s in ss.values()])


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
