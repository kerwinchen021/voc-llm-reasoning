"""Fit on a separate greedy-trajectory archive and validate the stop/continue decision."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
import json
import sys

import numpy as np
from tokenizers import Tokenizer

from audit_short_continuation_value import extension_prediction
from fit_action_training_phase1 import folds
from fit_sequential_short_vote import observe
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import archived_rows,cost,historical
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_v60_submitted_audit import read
from reserve_fresh_numeric_panels import SOURCE
from retrieve_short_action_gains import texts
from train_short_pairwise_ranking import assemble,measure
from transfer_legacy_continuation import history,forecast
import portable_voc

HASH=portable_voc.hash_file
PRICE=.5


def older(root):
    meta,bank,seeds,batches=controls(root,"477")
    audits,sources=historical(root)
    original=root/"mmlupro-477-full-batch-development/AUDIT.json"
    first=read(original)
    hold={k:SOURCE.overlap.trigrams(t[0]) for (k,_),t in texts(root).items()}
    for line in portable_voc.CROSS.with_name("cohort485.jsonl").read_text().splitlines():
        q=json.loads(line);hold[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
    excluded=[];max_sim=0.
    for k,q in bank.items():
        grams=SOURCE.overlap.trigrams(stem(q["question"]))
        score=max(len(t&grams)/max(1,len(t|grams)) for t in hold.values())
        max_sim=max(score,max_sim)
        if k in hold or score>=.85:excluded.append(k)
    tokenfile=portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer=Tokenizer.from_file(str(tokenfile))
    assert HASH(tokenfile)==read(root/"mmlupro-first-pass-blind-development/AUDIT.json")["registration"]["tokenizer"]
    state={};totals=defaultdict(Counter)
    for name,ids,seed,short,_,_ in batches:
        rows=archived_rows(root,audits,first,name,ids,seed,short)
        for k,r in zip(ids,rows,strict=True):
            q=bank[k];raw=r["draw"]["token_ids"];pair=[]
            for cap in (112,224):
                h,g,s,v=cost(r,cap,q,tokenizer);pair.append((h,g,v))
                totals[seed,cap].update(correct=h,generated=g,submitted=s,n=1)
            assert (k,seed) not in state
            entry=None
            if len(raw)>112 and k not in excluded:
                before,after=pair;ids112=raw[:112]
                rec=dict(draft_ids=ids112,draft=tokenizer.decode(ids112,skip_special_tokens=True),
                         prompt_tokens=r["prompt_tokens"],readout=r["profiles"]["112"]["readout"],finish="length",value=before[2])
                x=observe(q["question"],rec);x[3]=1.
                entry=(x,np.array([after[0]-before[0],(after[1]-112)/112.]))
            state[k,seed]=(tuple(raw),entry)
    assert len(state)==954 and len(bank)==477
    saved=read(root/"mmlupro-first-pass-blind-development/AUDIT.json")["by_seed"]
    for (seed,cap),s in totals.items():
        ref=saved[str(seed)][f"blind_{cap}"];assert all(s[k]==ref[k] for k in s)
    # Choose the first registered seed independently of outcome, retaining the
    # other seed for archive reconciliation and a duplicate-trajectory count.
    chosen={k:state[k,seeds[0]][1] for k in sorted(bank) if state[k,seeds[0]][1] is not None}
    return (np.array(list(chosen)),np.stack([v[0] for v in chosen.values()]),np.stack([v[1] for v in chosen.values()]),
        dict(seeds=list(seeds),training_seed=seeds[0],questions=len(bank),eligible=len(chosen),
             identical_paths=sum(state[k,seeds[0]][0]==state[k,seeds[1]][0] for k in bank),
             excluded=excluded,maximum_stem_jaccard=max_sim,sources=sources,source_meta=meta,original=HASH(original)))


def binary(actual,selected):
    y=actual[selected]
    cost=int(round(112*y[:,1].sum()));correct=int(y[:,0].sum())
    result=dict(n=len(actual),continued=int(selected.sum()),fixes=int((y[:,0]>0).sum()),losses=int((y[:,0]<0).sum()),
                gain=correct,added_gen=cost,utility=float(correct-PRICE*cost/1024))
    assert result["fixes"]-result["losses"]==correct
    return result


def run(root):
    portable_voc.bridge()
    a,x,y,source=older(root);b,z,v,destination=history(root)
    assert not set(a)&set(b)
    split=folds(a,5,"older-extend-selection-v1")
    candidates=[]
    for method in ("mean","ridge","forest"):
        oof=np.empty_like(y)
        for f in range(5):oof[split==f]=forecast(x[split!=f],y[split!=f],x[split==f],method)
        for threshold in (0.,.025,.05):
            chosen=oof[:,0]-PRICE*112*np.maximum(oof[:,1],0)/1024>threshold
            stats=binary(y,chosen)
            candidates.append(dict(model=method,threshold=threshold,stats=stats))
    candidate=max(candidates,key=lambda r:(r["stats"]["utility"],-r["stats"]["added_gen"]))
    est=forecast(x,y,z,candidate["model"])
    score=est[:,0]-PRICE*112*np.maximum(est[:,1],0)/1024
    selected=score>candidate["threshold"]
    results=dict(learned=binary(v,selected),all=binary(v,np.ones(len(b),bool)),none=binary(v,np.zeros(len(b),bool)))
    utility=v[:,0]-PRICE*112*v[:,1]/1024
    rng=np.random.default_rng(4112)
    ci={}
    for label,ref in (("all",np.ones(len(b))),("none",np.zeros(len(b)))):
        difference=(selected-ref)*utility
        boot=difference[rng.integers(len(b),size=(10000,len(b)))].mean(axis=1)
        ci[label]=dict(mean_delta=float(difference.mean()),interval95=np.quantile(boot,[.025,.975]).tolist())
    pools=assemble(root);target={}
    for group,rows in pools.items():
        held=[r for r in rows if r["paired"]];train=[r for k,rs in pools.items() if k!=group for r in rs]
        extra=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
        native=extension_prediction(extra,held);reg=predict(held,fit(train))
        external=forecast(x,y,np.stack([r["x"] for r in held]),candidate["model"])
        # Apply the fitted margin to extension only. Charge the actual target
        # branches when scoring; cost normalization is only for the forecast.
        external[:,0]-=candidate["threshold"];external[:,1]*=96/1024
        outcome={}
        for label,ext in (("current",native),("older_only",external),("equal_blend",.5*(native+external))):
            pred=np.concatenate([reg,ext[:,None,:]],axis=1)
            u=np.column_stack([np.zeros(len(held)),pred[:,:,0]-PRICE*np.maximum(pred[:,:,1],0.)])
            u[~np.stack([r["available"] for r in held])]=-np.inf
            outcome[label]=measure(held,u.argmax(axis=1))
        target[group]=outcome
    folder=root/"short-draft-continuation-development"
    atomic(folder/"GREEDY_SOURCE_TRANSFER.json",dict(independent=False,runner=HASH(Path(__file__)),train_archive=source,
           validation_archive=destination,training_trials=candidates,choice=candidate,validation=results,
           utility_ci_per_question=ci,current_policy_results=target,scope="Fit and select on 477 historical problems only, excluding exact ID and >=0.85 trigram overlaps with the 485 archive and all 126 development targets. Freeze the model and continuation margin before applying to 432 eligible 485 problems. These two historical archives are previously exposed development data. Also replay the chosen extension head in the fixed-price four-action system; other heads trained only outside each target group. Accuracy gain/change and added generated tokens on early/late greedy readouts are paired per question. No fresh holdout or actual new deployed wall timing."))
    print(source["eligible"],len(source["excluded"]),candidate,results,ci)
    for k,vv in target["ARC"].items():print(k,[(key,row["correct"],row["gen"]) for key,row in vv.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
