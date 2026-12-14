"""Run the preassigned SciQ development group after freezing, with two timed blind arms."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import act,bind,register,roster
from fit_sciq_word_reviews import answer,record
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer

SEEDS=(103303,103307)


def candidate(b,short,ps,model,frozen):
    cfg=frozen["config"];bias=np.array(frozen["bias"]);w=np.array(frozen["weights"])
    rows=act(b,short,ps,model,cfg[0])
    for (p,_),e in zip(ps,rows,strict=True):
        r,i=answer(record(e),cfg,bias,w)
        e["policy"]=dict(choice=i,text=r"\boxed{"+options(p.question)[i]+"}",gen=r["gen"],total=r["total"])
    return dict(rows=rows)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder,q,plan,model=bind(root)
    frozen=read(folder/"FROZEN.json")
    assert frozen["roster"]==hash_file(folder/"REGISTRATION.json")
    bank=roster(folder,"development")
    assert {v["id"] for v in bank}.isdisjoint(frozen["grouped_folds"])
    out=folder/"development";out.mkdir(exist_ok=True)
    seal=register(out/"REGISTRATION.json",dict(frozen=hash_file(folder/"FROZEN.json"),roster=hash_file(folder/"development.jsonl"),
        runner=hash_file(Path(__file__)),actions=hash_file(Path(act.__code__.co_filename)),selection=hash_file(Path(answer.__code__.co_filename)),
        baseline=hash_file(Path(baseline.__code__.co_filename)),seeds=list(SEEDS),arms=["original","candidate"],
        scope="Separate SciQ author-training development group, not the registered independent panel. Inference receives unrelated placeholder label, paired seed, order counterbalanced across batches and seeds. Report initialized backend wall (includes lazy compilation), post-hoc grade outside timer. Token costs include each submitted read; count original per-request receipts."))
    b=None;hashes={};details={s:{a:{} for a in ("original","candidate")} for s in SEEDS};walls={s:Counter() for s in SEEDS}
    for start in range(0,len(bank),8):
        batch=bank[start:start+8]
        for j,s in enumerate(SEEDS):
            ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in batch]
            order=["original","candidate"] if (start//8+j)%2==0 else ["candidate","original"]
            name=f"{start//8:03}-{s}.json";p=out/name
            if not p.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                arms={}
                for arm in order:
                    t=perf_counter()
                    arms[arm]=baseline(b,q,v60,ps) if arm=="original" else candidate(b,v60.short,ps,model,frozen)
                    arms[arm]["wall"]=perf_counter()-t
                atomic(p,dict(registration=seal,order=order,seed=s,arms=arms))
            raw=read(p);assert raw["registration"]==seal and raw["order"]==order and raw["seed"]==s
            hashes[name]=hash_file(p)
            for arm,a in raw["arms"].items():
                walls[s][arm]+=a["wall"]
                for item,v in zip(a["rows"],batch,strict=True):
                    if arm=="original":
                        assert item["problem_id"]==v["id"]
                        txt=(item["raw"].get("answer") or {}).get("text","");gen=item["output_tokens"];total=gen+item["input_tokens_submitted"]
                    else:
                        assert item["id"]==v["id"] and item["seed"]==s
                        chosen=item["policy"]
                        assert chosen["gen"]==item["gen"]+len(item["draws"])
                        assert chosen["total"]==item["total"]+sum(d["generated"]+d["submitted"] for d in item["draws"])
                        txt,gen,total=chosen["text"],chosen["gen"],chosen["total"]
                    details[s][arm][v["id"]]=dict(correct=int(grade_answer(txt,v["answer"],v["grader"]).correct),gen=gen,total=total)
            print(name,"completed",flush=True)
    result={}
    for s in SEEDS:
        arms={}
        for a,rs in details[s].items():
            assert len(rs)==len(bank)
            t=Counter();[t.update(r) for r in rs.values()]
            t["wall"]=walls[s][a];t["submitted"]=t["total"]-t["gen"]
            for k in ("gen","total"):
                point=frozen["forecasts"][str(s)][a][k]
                t[k+"_forecast_wape_pct"]=100*sum(abs(v[k]-point) for v in rs.values())/t[k]
            arms[a]=t
        orig,cand=arms["original"],arms["candidate"];n=len(bank)
        keys=[v["id"] for v in bank];ii=np.random.default_rng(103313).integers(0,n,(20000,n))
        paired={}
        for k in ("correct","gen","total"):
            v=np.array([[details[s][a][i][k] for i in keys] for a in ("original","candidate")])
            before,after=v[:,ii].sum(axis=2)
            metric=100*(after-before)/n if k=="correct" else 100*(1-after/before)
            paired[k]=np.quantile(metric,[.025,.975]).tolist()
        result[s]=dict(n=n,arms=arms,delta_pp=100*(cand["correct"]-orig["correct"])/n,
            generated_saving_pct=100*(1-cand["gen"]/orig["gen"]),total_saving_pct=100*(1-cand["total"]/orig["total"]),
            wall_saving_pct=100*(1-cand["wall"]/orig["wall"]),paired_95=paired,
            passes_development=cand["correct"]>orig["correct"] and 2*cand["gen"]<=orig["gen"])
    atomic(out/"VERIFIED.json",dict(independent=False,registration=seal,frozen=hash_file(folder/"FROZEN.json"),
        receipts=hashes,by_seed=result,details=details,scope="Fully measured paired development arms. Costs and predictions use model token counts, times from whole timed arm runs. Confidence intervals resample paired questions within seed."))
    print(result,flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
