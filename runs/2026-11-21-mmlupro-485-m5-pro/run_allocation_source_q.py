"""Run the frozen 143-question Q on all four development panels, with measured full policy time."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from buy_native_answer import ROOT,SEEDS
from collect_sciq_word_reviews import bind,register
from fit_allocation_source_q import features
from measure_native_budget_split import convert
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import lines
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed


def strategy(b,questions,seed,model):
    x=np.stack([features(q["question"]) for q in questions])
    x=np.clip((x-model["mean"])/model["scale"],-4,4)
    prediction=np.mean([x@np.array(h["weights"]).T+h["bias"] for h in model["heads"]],axis=0)
    long=prediction[:,0]>model["price_per_1024_generated"]*prediction[:,1]
    prompts=[b.prepare(q["question"]) for q in questions]
    initial=b.generate_many([(p,128 if g else 64,derived_seed(seed,q["id"],"checkpoint"),True)
        for p,q,g in zip(prompts,questions,long,strict=True)])
    ctxs=[p+d.token_ids+b.finalization_suffix(d) for p,d in zip(prompts,initial,strict=True)]
    requests=[(ctx,96 if g else 160,derived_seed(seed,q["id"],"capped-native-answer"),False)
        for ctx,g,q in zip(ctxs,long,questions,strict=True)]
    answers=b.generate_many(requests)
    rows={}
    for q,p,d,ctx,answer,g in zip(questions,prompts,initial,ctxs,answers,long,strict=True):
        result=convert(b,q["question"],d.token_ids,ctx,answer,96 if g else 160,{"prompt":len(p)})
        rows[q["id"]]=dict(long=bool(g),prompt=len(p),ctx=len(ctx),initial=d.token_ids,answer=answer.token_ids,
                           finish=answer.finish_reason,result=result)
    return rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,qmodel,plan,_=bind(root)
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    fit=parent/"budget-split/source-q";out=fit/"live";out.mkdir(exist_ok=True)
    model=read(fit/"FROZEN.json")["model"]
    source_ids=set().union(*(set(g["choices"]) for g in read(fit/"HELD_SOURCE.json")["report"].values()))
    question_bank={q["id"]:q for q in lines(parent/"prospective-math/cohort.jsonl")}
    for _,qs,_,_,_ in panels(root,word).values():question_bank.update({q["id"]:q for q in qs})
    assert len(question_bank)==80 and not source_ids.intersection(question_bank)
    audits=[parent/"prospective-math/live/VERIFIED.json",parent/"science-live/VERIFIED.json"]
    seal=register(out/"REGISTRATION.json",dict(frozen=hash_file(fit/"FROZEN.json"),runner=hash_file(Path(__file__)),
        conversion=hash_file(Path(__file__).with_name("measure_native_budget_split.py")),originals={p.parent.name:hash_file(p) for p in audits},
        seeds=list(SEEDS),scope="80 exposed development questions. Run complete frozen policy from prompt to answer on identical batches. Compare actual candidate wall to actual preceding Original70 window, excluding model load and grading. Separate windows. Regrade and verify each billed input and generated token."))
    b=None;panels_out={};receipts={}
    for path in audits:
        audit=read(path)
        for filename,h in audit["receipts"].items():
            ref=checked_batch(path.parent/filename,h)
            orig=ref["arms"]["original"]["rows"]
            panel=filename.rsplit("-",2)[0];seed=orig[0]["seed"]
            qs=[question_bank[c["problem_id"]] for c in orig]
            dest=out/filename
            if not dest.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                blind=[{k:q[k] for k in ("id","question")} for q in qs]
                tick=perf_counter();rows=strategy(b,blind,seed,model)
                atomic(dest,dict(registration=seal,rows=rows,seconds=perf_counter()-tick))
            raw=read(dest);assert raw["registration"]==seal;receipts[filename]=hash_file(dest)
            report=panels_out.setdefault(panel,{}).setdefault(str(seed),dict(rows=[],wall=[0.,0.]))
            report["wall"][0]+=ref["arms"]["original"]["wall"];report["wall"][1]+=raw["seconds"]
            old={r["id"]:r for r in audit["rows"][panel][str(seed)]}
            for q,c in zip(qs,orig,strict=True):
                k=q["id"];a=raw["rows"][k];v=a["result"];probe=v["readout"]
                gen=len(a["initial"])+len(a["answer"])+(probe["generated"] if probe else 0)
                total=gen+a["prompt"]+a["ctx"]+(probe["submitted"] if probe else 0)
                assert gen==v["gen"] and total==v["total"]
                report["rows"].append(dict(id=k,long=a["long"],prefix_match=c["original_state"]["reasoning"][:128 if a["long"] else 64]==a["initial"],
                    candidate=[int(grade_answer(v["text"],q["answer"],q["grader"]).correct),gen,total],original=old[k]["control"]))
            print(filename,flush=True)
    for ss in panels_out.values():
        for report in ss.values():
            rows=report["rows"];n=len(rows)
            a=np.array([r["candidate"] for r in rows]);o=np.array([r["original"] for r in rows])
            ix=np.random.default_rng(103313).integers(n,size=(20000,n))
            aa=a[ix].sum(axis=1);oo=o[ix].sum(axis=1)
            ci=np.column_stack([100*(aa[:,0]-oo[:,0])/n,100*(1-aa[:,1:]/oo[:,1:])])
            report.update(n=n,long=sum(r["long"] for r in rows),candidate=a.sum(axis=0).tolist(),original=o.sum(axis=0).tolist(),
                          paired95=np.quantile(ci,[.025,.975],axis=0).T.tolist())
    atomic(out/"VERIFIED.json",dict(independent=False,registration=seal,by_panel=panels_out,receipts=receipts))
    print({k:[ss[str(s)]["candidate"] for s in SEEDS] for k,ss in panels_out.items()})

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
