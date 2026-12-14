"""Use archived same-recipe 112-token short answers to learn when a full Original70 retry pays."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

import portable_voc
from fit_after_short_entry import prepare, stats
from fit_passage_value_action import design
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import cost
from mmlupro_initial_cap_checkpoint import checked_batch,controls
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from reserve_fresh_numeric_panels import SOURCE


def legacy(root):
    folder=root/"mmlupro-first-pass-blind-485-development";audit=read(folder/"AUDIT.json")
    source,qs,seeds,batches=controls(root,"485")
    assert source==audit["registration"]["source"]
    protected={r["id"]:SOURCE.overlap.trigrams(stem(r["question"])) for name in PANELS
               for r in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines())}
    grams={k:SOURCE.overlap.trigrams(stem(q["question"])) for k,q in qs.items()}
    near=SOURCE.overlap.nearest(protected,grams)
    skip={k for k,v in near.items() if v[1]>=SOURCE.overlap.CUTOFF}|(set(qs)&set(protected))
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    result=[]
    for name,ids,seed,_,_,orig in batches:
        file=audit["batches"][name];d=checked_batch(root/file["path"],file["sha256"])
        assert (ids,seed)==(d["ids"],d["seed"])
        for k,rec,c in zip(ids,d["rows"],orig["rows"],strict=True):
            if k in skip:continue
            q=qs[k];question=q["question"];assert (c["problem_id"],c["seed"])==(k,seed)
            right,g,sub,value=cost(rec,112,q,tokenizer);p=rec["profiles"]["112"]
            direct=p["direct_choice"] is not None;index=options(question).index(value)
            e=design(question);sel=np.zeros(7) if e is None else e[index]
            margin=0 if direct else p["readout"]["margin"]
            x=np.r_[direct,p["generated"]/112,min(20.,margin)/10,len(question)/1000,
                    sum(ch.isdigit() for ch in question)/100,sel]
            result.append(dict(key=k,x=x,delta=np.array([int(c["correct"])-right,c["output_tokens"]/1024.])))
    assert len(result)==2*(len(qs)-len(skip))
    return result,dict(audit=portable_voc.hash_file(folder/"AUDIT.json"),n_ids=len(qs)-len(skip),excluded=sorted(skip),
        near_cutoff=SOURCE.overlap.CUTOFF,seeds=list(seeds))


def predict(extra,train,test,weight):
    local=[dict(key=r["key"],x=r["x"],delta=(r["menu"][1,:2]-r["menu"][0,:2])/[1,1024.]) for r in train]
    pools=[local]+([extra] if weight else [])
    x=np.stack([r["x"] for pool in pools for r in pool])
    y=np.stack([r["delta"] for pool in pools for r in pool]);z=np.stack([r["x"] for r in test]);heads=[]
    for j in range(5):
        rng=np.random.default_rng(8812+j);weights=[]
        for i,pool in enumerate(pools):
            ids=np.unique([r["key"] for r in pool]);freq=Counter(rng.choice(ids,len(ids),replace=True))
            factor=weight*len(local)/len(extra) if i else 1.
            weights.extend(freq[r["key"]]*factor/2 for r in pool)
        sc=StandardScaler().fit(x,sample_weight=weights)
        head=Ridge(alpha=6.).fit(sc.transform(x),y,sample_weight=weights)
        heads.append(head.predict(sc.transform(z)))
    return np.mean(heads,axis=0)


def choose(rows,pred,price,margin):
    outputs=[]
    for r,p in zip(rows,pred):
        advantage=p[0]-price*p[1]
        keep=r["baseline"];act=1 if advantage>margin else 0 if advantage< -margin else keep
        # Pass exact chosen actions through the existing ledger evaluator.
        x=np.zeros((4,2));x[act,0]=2;outputs.append(x)
    return np.stack(outputs)


def report(rs,f,pred,price,margin):
    # stats() sets the baseline's value to zero. For an explicit baseline
    # choice, all other options must be strictly lower.
    arr=choose(rs,pred,price,margin);arr[:,:,0]-=1
    return stats(rs,f,arr,0,0)


def run(root):
    active,fixed=prepare(root);extra,src=legacy(root)
    a,b=active["fit_old"],active["fit_fresh"];train=a+b
    test=active["complement_old"]+active["complement_fresh"];f=fixed["fit_old"]+fixed["fit_fresh"]
    prices=(0.,.125,.25,.5,1.,2.);margins=(0.,.1,.25,.5,10.);trials={}
    for weight in (0.,1.,4.):
        z=np.concatenate([predict(extra,b,a,weight),predict(extra,a,b,weight)])
        for p in prices:
            for m in margins:trials[weight,p,m]=report(train,f,z,p,m)["by_seed"]
    def rank(k):
        ss=trials[k].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),min(s["correct"]-s["original"] for s in ss),
                sum(s["correct"] for s in ss),-sum(s["gen"] for s in ss))
    details={}
    for w in (0.,1.,4.):
        best=max((k for k in trials if k[0]==w),key=rank);_,p,m=best
        details[str(w)]=dict(price=p,margin=m,source=trials[best],
            result=report(test,fixed["complement_old"]+fixed["complement_fresh"],predict(extra,train,test,w),p,m))
    selected=max(trials,key=rank)
    dest=root/"short-option-rotation-development/mmlu-transfer"
    atomic(dest/"LEGACY_SHORT_TRANSFER.json",dict(independent=False,runner=portable_voc.hash_file(Path(__file__)),
        prior=portable_voc.hash_file(dest/"AFTER_SHORT_ENTRY.json"),external=src,selected=list(selected),weights=details,
        scope="Fit payoff and incremental generated cost of buying Original70 after short_112. Training-only price and deadband chosen by leaving out each entire local fit source. Sampled legacy questions have the same short answer prompt and cutoff; legacy profiles derive from saved 224-token greedy draws. Local direct triggers use fresh subset fallback bills. Non-short paths are fixed. All results are development replay."))
    for w,d in details.items():print(w,d["price"],d["margin"],[(k,s["correct"],s["gen"]) for k,s in d["result"]["by_seed"].items()])
    print(selected,src)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
