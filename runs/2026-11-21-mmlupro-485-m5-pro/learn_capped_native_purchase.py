"""Learn when to purchase capped ordinary STOP answers from matched full-state records."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from audit_capped_native_rescue import first_box
from audit_original_replacement import original_rows
from fit_matched_native_rotation import bias_for
from fit_native_stop_deferral import acquire
from learn_native_entry_disputes import pair,learn
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from voc_baseline.grading import grade_answer


def featurize(r,choice,prob):
    native=np.asarray(r["ro"]["scores"])
    return np.r_[r["x"],native.max()-native[choice],prob,r["length"]/256,
                 r["entry"]==choice,r["first"]==choice,r["fused"]==choice]


def get_data(root):
    from stochastic_voc import short_path
    f=root/"short-option-rotation-development"
    data,_,_=acquire(root);controls,_=original_rows(root)
    ds={}
    for n,h in read(f/"ENTRY_GATE.json")["training_receipts"].items():ds.update(checked_batch(f/n,h)["rows"])
    for name in ("old","fresh"):
        for r in data[name]:r["draws"]=ds[r["id"]]
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    records=defaultdict(list)
    def prepare(r,stage,bias):
        n=r[stage];return pair(dict(r,ro=n["readout"],length=n["length"]),bias,"native")
    for target,rows in data.items():
        train=[r for name in ("old","fresh") if name!=target for r in data[name]]
        bias=bias_for(train)
        stage="early" if target=="ARC" else "late"
        held=[prepare(r,stage,bias) for r in rows]
        heads=[prepare(r,"early",bias) for r in train];ps,_=learn(heads,held)
        q_actions={}
        if target=="ARC":
            for r in read(f/"live-complete/CAPPED_Q_FINAL.json")["states"]:q_actions[r["id"],r["seed"]]=r
        for r,p in zip(held,ps,strict=True):
            k,s=r["id"],r["seed"];original=controls[k,s];n=r[stage]
            choice=r["entry"] if r["entry"]!=r["first"] and p>.5 else r["fused"]
            initial=int(r["target"][choice]);gen=n["gen"]+2;total=gen+n["sub"]+sum(d["submitted"] for d in r["draws"][:2])
            if target=="ARC":
                fixture=q_actions[k,s];assert (initial,gen,total)==(fixture["current"],fixture["current_gen"],fixture["current_total"])
                stop=fixture["stop"];v={int(c):arm for c,arm in fixture["arms"].items()}
            else:
                raw=original["raw"];stop=raw["action"]=="STOP";v={}
                pos=None;val=None;tokens=0;submitted=0
                if stop:
                    ids=raw["answer"]["token_ids"];tokens=len(ids);submitted=raw["cost"]["input_tokens_submitted"]
                    assert tokens==raw["cost"]["generated_tokens"] and raw["cost"]["inference_calls"]==1
                    vals=options(original["original_state"]["question"])
                    pos,val=first_box(ids,tokenizer,vals,short_path)
                for cap in (128,256,512):
                    added=min(pos or tokens,cap);hit=int(r["target"][vals.index(val)]) if pos is not None and pos<=cap else initial
                    v[cap]=[hit,added,added+submitted]
            records[target].append(dict(id=k,seed=s,x=featurize(r,choice,p),stop=stop,v=v,base=initial,gen=gen,total=total,
                                    original=r["original"],cg=r["cg"],ct=r["ct"]))
    return records


def model(train,cap):
    eligible=[r for r in train if r["stop"]]
    x=np.stack([r["x"] for r in eligible])
    y=np.array([[v["v"][cap][0]-v["base"],v["v"][cap][1]/1024] for v in eligible])
    keys=[r["id"] for r in eligible];ids=np.unique(keys);heads=[]
    for i in range(5):
        c=Counter(np.random.default_rng(7327+i).choice(ids,len(ids),replace=True))
        w=np.array([c[k]/2 for k in keys]);sc=StandardScaler().fit(x,sample_weight=w)
        m=Ridge(alpha=20.).fit(sc.transform(x),y,sample_weight=w);heads.append((sc,m))
    return heads


def predictions(source,rows,cap):
    x=np.stack([r["x"] for r in rows])
    return np.mean([m.predict(sc.transform(x)) for sc,m in model(source,cap)],axis=0)


def report(rows,pred,cap,price):
    by=defaultdict(Counter);choices={}
    for r,(gain,cost) in zip(rows,pred,strict=True):
        buy=bool(r["stop"] and gain>price*max(0.,cost));h,g,t=r["v"][cap] if buy else [r["base"],0,0]
        by[str(r["seed"])].update(n=1,correct=h,gen=r["gen"]+g,total=r["total"]+t,buy=int(buy),fix=int(h>r["base"]),
                 spoil=int(h<r["base"]),base=r["base"],original=r["original"],original_gen=r["cg"],original_total=r["ct"])
        choices[f'{r["id"]}/{r["seed"]}']=buy
    return dict(stats=by,choices=choices)


def run(root):
    data=get_data(root);old,fresh,test=[data[k] for k in ("old","fresh","ARC")]
    trials={};pool=old+fresh
    for cap in (128,256,512):
        cross=[(held,predictions(src,held,cap)) for src,held in ((old,fresh),(fresh,old))]
        for price in (0.,.25,.5,1.,2.,4.):
            ss=[s for rows,pred in cross for s in report(rows,pred,cap,price)["stats"].values()]
            rank=[-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),
                min((s["correct"]-s["base"])/s["n"] for s in ss),sum(s["correct"] for s in ss),-sum(s["total"] for s in ss)]
            trials[cap,price]=rank
    best=max(trials,key=trials.get);result={}
    for cap,price in sorted({best,(128,.5),(256,.5),(512,.5)}):
        result[f"{cap}/{price}"]=report(test,predictions(pool,test,cap),cap,price)
    dest=root/"short-option-rotation-development/live-complete"
    atomic(dest/"CAPPED_Q_PURCHASE.json",dict(independent=False,runner=hash_file(Path(__file__)),parent=hash_file(dest/"CAPPED_Q_FINAL.json"),
        full_state_source=hash_file(dest.parent/"stop-deferral/AUDIT.json"),source_eligible={k:sum(r["stop"] for r in rs) for k,rs in data.items()},
        source_choice=best,trials={f"{c}/{p}":z for (c,p),z in trials.items()},results=result,wall_seconds=None,
        scope="Estimate expected change in accuracy and extra generation among ordinary Q STOP decisions. MMLU labels come from full-state ordinary STOP records at exactly the archived full native checkpoint. ARC uses real action traces at its earlier native stop. Complete each acquired input, bill generated tokens to cap or a valid box. Source-only configuration selection; source and target stopping states differ. This is development replay."))
    print(best,[(k,[(s['correct'],s['gen'],s['buy']) for s in v['stats'].values()]) for k,v in result.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
