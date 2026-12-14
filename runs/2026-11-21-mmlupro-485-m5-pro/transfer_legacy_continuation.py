"""Test whether paired early/late readouts on archived greedy drafts predict continuation value."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from audit_short_continuation_value import extension_prediction
from fit_action_training_phase1 import folds
from fit_sequential_short_vote import observe
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import cost
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from reserve_fresh_numeric_panels import SOURCE
from retrieve_short_action_gains import texts
from train_short_pairwise_ranking import assemble,measure
import portable_voc

HASH=portable_voc.hash_file


def history(root):
    parent=root/"mmlupro-first-pass-blind-485-development/AUDIT.json"
    audit=read(parent);reg=audit["registration"]
    roster=portable_voc.CROSS.with_name("cohort485.jsonl")
    bank={r["id"]:r for r in map(json.loads,roster.read_text().splitlines())}
    seal=portable_voc.verify_inputs(portable_voc.CROSS,reg["registration"])
    assert set(seal["ids"])==set(bank) and reg["caps"]==[112,224] and reg["model"]==portable_voc.MODEL_SHA
    tokenfile=portable_voc.MODEL.with_name("tokenizer.json");assert HASH(tokenfile)==reg["tokenizer"]
    tokenizer=Tokenizer.from_file(str(tokenfile))
    targets={k:SOURCE.overlap.trigrams(t[0]) for (k,_),t in texts(root).items()};assert len(targets)==126
    excluded=[];overlap=0.
    for k,q in bank.items():
        grams=SOURCE.overlap.trigrams(stem(q["question"]))
        score=max(len(grams&t)/max(len(grams|t),1) for t in targets.values())
        overlap=max(overlap,score)
        if k in targets or score>=.85:excluded.append(k)
    seen=set();pairs=defaultdict(list);counts=defaultdict(Counter);paths=defaultdict(set)
    for digest in audit["batches"].values():
        b=checked_batch(root/digest["path"],digest["sha256"]);seed=b["seed"]
        for k,item in zip(b["ids"],b["rows"],strict=True):
            assert (k,seed) not in seen;seen.add((k,seed))
            q=bank[k];bycap={c:cost(item,c,q,tokenizer) for c in (112,224)}
            for cap,(hit,g,sub,_) in bycap.items():
                counts[seed,cap].update(correct=hit,generated=g,submitted=sub,n=1)
            ids=item["draw"]["token_ids"];paths[k].add(tuple(ids))
            if k in excluded or len(ids)<=112:continue
            short,full=bycap[112],bycap[224]
            raw=dict(draft_ids=ids[:112],draft=tokenizer.decode(ids[:112],skip_special_tokens=True),
                     prompt_tokens=item["prompt_tokens"],readout=item["profiles"]["112"]["readout"],finish="length",value=short[3])
            x=observe(q["question"],raw);x[3]=1.
            # If the first readout was already purchased, all newly sampled tokens plus
            # the final readout are incremental. Never subtract the first answer suffix.
            y=np.array([full[0]-short[0],(full[1]-112)/112.])
            pairs[k].append((x,y))
    assert len(seen)==970 and len(paths)==485
    for (seed,cap),v in counts.items():
        original=audit["by_seed"][str(seed)][f"blind_{cap}"]
        assert all(original[key]==n for key,n in v.items())
    keys=sorted(pairs);x=[];y=[]
    for k in keys:
        sample=pairs[k]
        assert len(sample)==2 and len(paths[k])==1
        assert np.allclose(sample[0][0],sample[1][0]) and np.array_equal(sample[0][1],sample[1][1])
        x.append(sample[0][0]);y.append(sample[0][1])
    y=np.asarray(y)
    return np.asarray(keys),np.asarray(x),y,dict(archive=HASH(parent),roster=HASH(roster),tokenizer=HASH(tokenfile),
           original_states=len(seen),identical_token_paths=sum(len(v)==1 for v in paths.values()),
           eligible_states=sum(len(v) for v in pairs.values()),eligible_questions=len(keys),
           changes=dict(fixes=int((y[:,0]>0).sum()),losses=int((y[:,0]<0).sum()),unchanged=int((y[:,0]==0).sum())),
           excluded=excluded,maximum_stem_jaccard=overlap,target_questions=len(targets))


def forecast(x,y,z,method):
    if method=="mean":return np.broadcast_to(y.mean(axis=0),(len(z),2)).copy()
    if method=="ridge":
        scaler=StandardScaler().fit(x)
        return Ridge(alpha=20.).fit(scaler.transform(x),y).predict(scaler.transform(z))
    return ExtraTreesRegressor(n_estimators=96,min_samples_leaf=12,max_depth=6,n_jobs=1,random_state=7312).fit(x,y).predict(z)


def metrics(y,z):
    g=y[:,0];d=g!=0
    return dict(states=len(g),gain_mean=float(g.mean()),gain_mse=float(np.mean((g-z[:,0])**2)),
                gain_bias=float(np.mean(z[:,0]-g)),changes=int(d.sum()),
                discordant_auc=float(roc_auc_score(g[d]>0,z[d,0])) if len(set(g[d]))==2 else None,
                cost_wape_pct=float(100*np.abs(y[:,1]-np.maximum(z[:,1],0)).sum()/y[:,1].sum()))


def run(root):
    portable_voc.bridge()
    ids,x,y,provenance=history(root);split=folds(ids,5,"legacy-extend-v1")
    methods=("mean","ridge","forest");quality={}
    for method in methods:
        z=np.empty_like(y)
        for f in range(5):
            z[split==f]=forecast(x[split!=f],y[split!=f],x[split==f],method)
        quality[method]=metrics(y,z)
    # Select from historical question-held-out forecasts only.
    chosen=min(methods,key=lambda m:quality[m]["gain_mse"])
    pools=assemble(root);results={}
    for target,group in pools.items():
        test=[r for r in group if r["paired"]]
        train=[r for k,rs in pools.items() if k!=target for r in rs]
        extra=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        current=extension_prediction(extra,test)
        legacy=forecast(x,y,np.stack([r["x"] for r in test]),chosen)
        legacy[:,1]*=96./1024
        base=predict(test,fit(train))
        truth=np.stack([r["menu"][3,:2]-r["menu"][0,:2] for r in test]).astype(float)
        eligible=np.array([r["available"][3] for r in test]);truth[:,1]/=1024.
        outcomes={}
        for label,est in (("current",current),("legacy_gain_only",np.column_stack((legacy[:,0],current[:,1]))),
                          ("legacy_both",legacy),("equal_blend",(current+legacy)/2)):
            pred=np.concatenate([base,est[:,None,:]],axis=1)
            scores=np.column_stack([np.zeros(len(test)),pred[:,:,0]-.5*np.maximum(0,pred[:,:,1])])
            scores[~np.stack([r["available"] for r in test])]=-np.inf
            acts=scores.argmax(axis=1)
            outcomes[label]=dict(stats=measure(test,acts),quality=metrics(truth[eligible],est[eligible]),
                                 choices={f'{r["id"]}/{r["seed"]}':int(v) for r,v in zip(test,acts,strict=True)})
        results[target]=outcomes
    dest=root/"short-draft-continuation-development"
    ref=read(dest/"ACTION_VALUE.json")["measured_extension"]
    for source,group in results.items():
        for k,v in group["current"]["stats"].items():
            assert [v[h] for h in ("correct","gen","total")]==[ref[k]["rule"]["new_"+h] for h in ("correct","gen","total")]
    atomic(dest/"LEGACY_CONTINUATION_TRANSFER.json",dict(independent=False,runner=HASH(Path(__file__)),legacy=provenance,
           historical_oof=quality,selected=chosen,groups=results,target=HASH(dest/"ACTION_VALUE.json"),
           scope="One row per distinct eligible historical question: two greedy parent seeds have identical archived tokens and early/late grading for these questions. Both prefixes come from one uninterrupted 224-token greedy generation. Target is a separately seeded 96-token continuation on a temperature-0.6 first draft. Historical incremental generation forecast scales by the cap ratio; actual target bills are always used for evaluation. Hold target groups completely out of native head training. No deployed wall time, independent test or new inference."))
    print(provenance,quality,chosen)
    for k,g in results["ARC"].items():print(k,[(p,v["correct"],v["gen"]) for p,v in g["stats"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
