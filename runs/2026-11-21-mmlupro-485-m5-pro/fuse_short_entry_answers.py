"""Pay for complementary short answers, then select an option using all observed evidence."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from combine_native_rotation_evidence import centered
from fit_after_short_entry import prepare
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from route_before_native_checkpoint import dataset


def signals(root):
    f=root/"short-option-rotation-development";out=f/"mmlu-transfer"
    records={}
    for n,h in read(f/"MATCHED_NATIVE_TRANSFER.json")["receipts"].items():
        if n.startswith("source-"):
            for r in checked_batch(f/"matched-prefixes"/n,h)["rows"]:records[r["id"],r["seed"]]=r["readout"]
    for n,h in read(out/"AUDIT.json")["receipts"].items():
        for r in checked_batch(out/n,h)["rows"]:records[r["id"],r["seed"]]=r["native"]["readout"]
    draft={}
    for n,h in read(out/"short-costs/AUDIT.json")["receipts"].items():
        s=checked_batch(out/"short-costs"/n,h);seed=int(n.rsplit("-",1)[1][:-5])
        for k,r in zip(s["ids"],s["draws"],strict=True):draft[k,seed]=r
    snippet={}
    for n,h in read(out/"retrieved/AUDIT.json")["receipts"].items():
        snippet.update(checked_batch(out/"retrieved"/n,h)["records"])
    return records,draft,snippet


def aligned(ds):
    return centered(sum(np.array(d["logits"])[np.argsort(d["order"])] for d in ds))


def prepare_fusion(root):
    groups=dataset(root);a,fixed=prepare(root)
    numeric,shorts,snippets=signals(root)
    vocabulary=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    for group,rows in a.items():
        obs={(r["id"],r["seed"]):r for r in groups[group]}
        for r in rows:
            k,s=r["key"],r["seed"];base=obs[k,s];d=shorts[k,s];ds=snippets[k]["draws"]
            direct=d["scores"] is None
            short=np.eye(4)[d["choice"]] if direct else centered(d["scores"])
            native=centered(numeric[k,s]["scores"]);entry=aligned(base["draws"][:2]);snippet=aligned(ds)
            sig=[short,native,entry,snippet]
            votes=np.array([np.eye(4)[x.argmax()] for x in sig])
            r["X"]=np.column_stack([short,native,entry,snippet,*votes,votes.sum(axis=0),
                     short*(native+entry)/2,short*snippet,native*entry,
                     np.full(4,float(direct)),float(direct)*short,draft_length(d)*short])
            r["target"]=base["target"]
            # Menu 2 includes short plus frozen early (including its letter reads).
            r["gen"]=int(r["menu"][2,1])+sum(x["generated"] for x in ds)
            r["total"]=int(r["menu"][2,2])+sum(x["submitted"]+x["generated"] for x in ds)
            # The fused answer can differ from every emitted answer; charge the
            # entire newly selected value even on agreements for a uniform bound.
            # Value texts come from the original roster, never the answer key.
    import json
    from probe_prompt_option_margin import PANELS
    questions={r["id"]:r["question"] for name in PANELS for r in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines())}
    for rs in a.values():
        for r in rs:r["emit"]=[len(vocabulary.encode(v+"}",add_special_tokens=False).ids) for v in options(questions[r["key"]])]
    return a,fixed


def run(root):
    a,fixed=prepare_fusion(root)
    old,new=a["fit_old"],a["fit_fresh"];train=old+new;test=a["complement_old"]+a["complement_fresh"]
    configs=("votes","scores","ridge");validation={};f=fixed["fit_old"]+fixed["fit_fresh"]
    for mode in configs:
        z=score(new,old,mode)+score(old,new,mode);validation[mode]=summarize(train,f,z)
    def rank(m):
        ds=validation[m]["by_seed"].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ds),min(s["correct"]-s["original"] for s in ds),
                sum(s["correct"] for s in ds),-sum(s["gen"] for s in ds))
    best=max(configs,key=rank)
    outcomes={m:summarize(test,fixed["complement_old"]+fixed["complement_fresh"],score(train,test,m)) for m in configs}
    out=root/"short-option-rotation-development/mmlu-transfer"
    atomic(out/"PAID_SHORT_FUSION.json",dict(independent=False,runner=hash_file(Path(__file__)),prior=hash_file(out/"AFTER_SHORT_ENTRY.json"),
        validation=validation,chosen=best,outcomes=outcomes,wall_seconds=None,
        scope="Keep non-blind baseline. On 112-token short entries always pay for the short answer, native early checkpoint plus two position-rotated question reads, two excerpt reads, and full emitted numerical answer. Scores and costs are real components; there is no end-to-end wall for this mixture. Learn and select fusion using the two original source halves with whole-source cross-validation. Other halves remain development."))
    print(best,[(k,[(n,s["correct"],s["gen"]) for n,s in v["by_seed"].items()]) for k,v in outcomes.items()])


def draft_length(d):return d["draft_generated"]/112.


def score(train,test,mode):
    if mode=="votes":return [int((r["X"][:,8]+.01*r["X"][:,0]).argmax()) for r in test]
    if mode=="scores":return [int(r["X"][:,:4].sum(axis=1).argmax()) for r in test]
    X=np.concatenate([r["X"] for r in train]);y=np.concatenate([r["target"] for r in train])
    Z=np.concatenate([r["X"] for r in test]);heads=[]
    keys=np.unique([r["key"] for r in train])
    for j in range(5):
        c=Counter(np.random.default_rng(9021+j).choice(keys,len(keys),replace=True));w=np.repeat([c[r["key"]]/2 for r in train],4)
        sc=StandardScaler().fit(X,sample_weight=w);fit=LogisticRegression(C=.1,max_iter=400).fit(sc.transform(X),y,sample_weight=w)
        heads.append(fit.predict_proba(sc.transform(Z))[:,1].reshape(-1,4))
    return list(np.mean(heads,axis=0).argmax(axis=1))


def summarize(rs,fixed,indices):
    summary=defaultdict(Counter);choices={}
    for r in fixed:
        h,g,t=map(int,r["baseline"]);ch,cg,ct=map(int,r["ref"])
        summary[f'{r["group"]}/{r["seed"]}'].update(n=len(r["ids"]),correct=h,gen=g,total=t,original=ch,original_gen=cg,original_total=ct)
    for r,i in zip(rs,indices,strict=True):
        ch,cg,ct=map(int,r["ref"]);emit=r["emit"][i];h=int(r["target"][i])
        summary[f'{r["group"]}/{r["seed"]}'].update(n=1,correct=h,gen=r["gen"]+emit,total=r["total"]+emit,
            original=ch,original_gen=cg,original_total=ct,selected=1)
        choices[f'{r["key"]}/{r["seed"]}']=int(i)
    return dict(by_seed=summary,choices=choices)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
