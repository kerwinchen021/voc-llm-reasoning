"""Estimate the marginal value of repairing vs restarting after a 96-token draft."""
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_sequential_short_vote import observe
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer
import portable_voc


def data(root):
    groups,hashes=prepare(root)
    out=root/"first-short-repair-development";audit=read(out/"AUDIT.json");rows={}
    for panel,batches in groups.items():
        dest=rows.setdefault("ARC" if panel.startswith("ARC") else panel,[])
        for file,entries in batches.items():
            batch=checked_batch(out/panel/file,audit["receipts"][panel][file])
            for (q,d,c),r in zip(entries,batch["rows"],strict=True):
                assert c["seed"]==r["seed"] and q["id"]==r["id"]==d["id"]
                def hit(value):
                    return int(grade_answer(r"\boxed{"+value+"}",q["answer"],q["grader"]).correct)
                a=r["repair"]
                start=np.array([hit(d["value"]),d["gen"],d["gen"]+d["sub"]])
                ctrl=np.array([int(c["correct"]),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]])
                repair=start.copy()
                if a:
                    repair+=np.array([0,a["gen"],a["gen"]+a["sub"]]);repair[0]=hit(a["value"])
                original=start+ctrl;original[0]=ctrl[0]
                dest.append(dict(id=q["id"],seed=c["seed"],panel=panel,x=observe(q["question"],d),allowed=a is not None,
                                 v=np.stack([start,repair,original]),control=ctrl))
    return rows


def fit(rows):
    x=np.stack([r["x"] for r in rows]);v=np.stack([r["v"] for r in rows])
    # Relative to accepting the first draft, both alternatives pay only their
    # additional calls. Costs are estimated from training outcomes and clipped at zero.
    target=(v-v[:,:1])[:,1:,:2].astype(float);target[:,:,1]/=1024
    keys=np.array([r["id"] for r in rows]);ids=np.unique(keys);heads=[]
    for j in range(5):
        rng=np.random.default_rng(7327+j)
        sampled=rng.choice(ids,len(ids),replace=True);counts=Counter(sampled)
        weight=np.array([counts[k]/2 for k in keys]);scale=StandardScaler().fit(x,sample_weight=weight)
        reg=Ridge(alpha=20.).fit(scale.transform(x),target.reshape(len(x),4),sample_weight=weight)
        heads.append(dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=reg.coef_.tolist(),bias=reg.intercept_.tolist()))
    return heads


def predict(rows,heads):
    x=np.stack([r["x"] for r in rows]);pred=[]
    for h in heads:
        z=(x-np.asarray(h["mean"]))/h["scale"];pred.append(z@np.asarray(h["coef"]).T+h["bias"])
    return np.mean(pred,axis=0).reshape(len(rows),2,2)


def evaluate(rows,pred,price):
    gain=pred[:,:,0]-price*np.maximum(0,pred[:,:,1])
    gain[[not r["allowed"] for r in rows],0]=-np.inf
    selected=np.column_stack([np.zeros(len(rows)),gain]).argmax(axis=1)
    result={};decisions={}
    for r,i in zip(rows,selected,strict=True):
        key=(r["panel"],r["seed"]);s=result.setdefault(key,Counter());hit,g,t=map(int,r["v"][i]);c,cg,ct=map(int,r["control"])
        s.update(n=1,correct=hit,generated=g,total=t,control_correct=c,control_generated=cg,control_total=ct,
                 first=int(i==0),repair=int(i==1),restart=int(i==2))
        decisions[r["id"]+"/"+str(r["seed"])]=int(i)
    return {p+":"+str(s):v for (p,s),v in result.items()},decisions


def run(root):
    panels=data(root);result={}
    for target,held in panels.items():
        sub=[k for k in panels if k!=target];a,b=[panels[k] for k in sub]
        estimates=[predict(a,fit(b)),predict(b,fit(a))];trials=[]
        for price in (0.,.0625,.125,.25,.5,1.,2.,4.,8.,16.):
            cv=[evaluate(rows,pred,price)[0] for rows,pred in zip((a,b),estimates,strict=True)]
            stats=[r for g in cv for r in g.values()]
            rank=[-max(max(0.,2*r["generated"]/r["control_generated"]-1.) for r in stats),
                  min((r["correct"]-r["control_correct"])/r["n"] for r in stats),
                  sum(r["correct"] for r in stats),-sum(r["total"] for r in stats)]
            trials.append(dict(price=price,rank=rank))
        best=max(trials,key=lambda r:r["rank"]);pooled=a+b
        assert {r["id"] for r in pooled}.isdisjoint(r["id"] for r in held)
        heads=fit(pooled);scores,decisions=evaluate(held,predict(held,heads),best["price"])
        result[target]=dict(training=sub,trials=trials,price=best["price"],heads=heads,by_panel=scores,decisions=decisions)
        print(target,best["price"],[(s,r["correct"],r["generated"],r["first"],r["repair"],r["restart"]) for s,r in scores.items()])
    out=root/"first-short-repair-development"
    atomic(out/"PAIRED_VALUE_TRANSFER.json",dict(independent=False,held_source=result,actions=["accept_first","repair","restart_original70"],
        source=portable_voc.hash_file(out/"AUDIT.json"),runner_sha=portable_voc.hash_file(Path(__file__)),
        scope="Leave each of old MMLU32, fresh MMLU32, pooled ARC30 out in turn. The other two groups leave each other out to choose the cost multiplier under per-panel and per-seed budgets. Five question-bootstrap heads estimate paired gains and incremental generated tokens on the observed draft. Select by predicted utility. Charge actual submitted inputs and full repair or restart. Replay only; no end-to-end timing. Both MMLU groups are drawn from the same auxiliary source; all cohorts are development."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
