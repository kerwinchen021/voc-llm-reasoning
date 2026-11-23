"""Transport two equal-cap allocations to 96 disjoint author-training questions."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from buy_native_answer import ROOT, SEEDS
from collect_sciq_word_reviews import bind, register
from fit_range_original_pairs import terminal
from measure_native_budget_split import convert
from measure_stream_review import batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation, derived_seed


def measure(b, questions, originals):
    rows = {q["id"]:{} for q in questions}
    for width,cap in ((64,160),(128,96)):
        contexts=[]
        requests=[]
        for q,c in zip(questions,originals,strict=True):
            state=c["original_state"]
            ids=state["reasoning"][:width]
            reason="think_end" if ids and ids[-1]==b.think_end else "length"
            ctx=state["prompt"]+ids+b.finalization_suffix(Generation([],"",reason,0))
            contexts.append(ctx)
            requests.append((ctx,cap,derived_seed(c["seed"],q["id"],"capped-native-answer"),False))
        draws=b.generate_many(requests)
        for q,c,ctx,d in zip(questions,originals,contexts,draws,strict=True):
            state=c["original_state"]
            result=convert(b,q["question"],state["reasoning"][:width],ctx,d,cap,{"prompt":len(state["prompt"])})
            rows[q["id"]][f"{width}.{cap}"]=dict(result=result,ids=d.token_ids,finish=d.finish_reason,
                prompt=len(state["prompt"]),initial=min(width,len(state["reasoning"])),ctx=len(ctx))
    return rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,qmodel,plan,_=bind(root)
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    out=parent/"budget-split/mmlu-author-training"
    out.mkdir(exist_ok=True)
    previous=read(parent/"PURCHASE_FROZEN.json")
    ref={name:row for name,row in batches(root,"source") if row[0]=="MMLU"}
    ids={q["id"] for _,qs,_,_,_ in ref.values() for q in qs}
    assert len(ids)==96 and ids.isdisjoint(previous["ids"])
    registration=out/"REGISTRATION.json"
    runner=hash_file(Path(__file__))
    # The initial encoder wrote the seed tuple as a JSON list. Its receipts use that original runner hash.
    first_runner="0d60d054a069a07cfd2df4faaab1db84ade00f63158be7ecb8042bc5a2b16176"
    if registration.exists() and read(registration)["runner"]==first_runner:
        runner=first_runner
    seal=register(registration,dict(runner=runner,conversion=hash_file(Path(__file__).with_name("measure_native_budget_split.py")),
        original_q=qmodel.sha256,source=hash_file(parent/"budget-split/PAIRED.json"),controls={n:r[-1] for n,r in ref.items()},
        seeds=list(SEEDS),width_and_answer_cap=[[64,160],[128,96]],scope="96 previously exposed MMLU auxiliary-training questions disjoint from the 47 paired sources. Existing actual Original70 prefixes, newly sampled native terminal answers with the same per-question answer seed and equal maximum reasoning+answer length. Include fresh offered-option scoring when no complete answer is available. Training transport diagnostic. No independent labels, deployment Q fit, or whole-policy timing."))
    backend=None
    results={}
    receipts={}
    for name,(_,qs,cs,_,h) in ref.items():
        p=out/name
        if not p.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            tick=perf_counter()
            rows=measure(backend,qs,cs)
            atomic(p,dict(registration=seal,control=h,seconds=perf_counter()-tick,rows=rows))
        raw=read(p)
        assert raw["registration"]==seal and raw["control"]==h
        receipts[name]=hash_file(p)
        for q,c in zip(qs,cs,strict=True):
            k=q["id"]
            assert k==c["problem_id"]
            row={"original":terminal(q,c)}
            for key,v in raw["rows"][k].items():
                result=v["result"];probe=result["readout"]
                generated=v["initial"]+len(v["ids"])+(probe["generated"] if probe else 0)
                total=generated+v["prompt"]+v["ctx"]+(probe["submitted"] if probe else 0)
                assert [generated,total]==[result["gen"],result["total"]]
                row[key]=[int(grade_answer(result["text"],q["answer"],q["grader"]).correct),generated,total]
            results.setdefault(k,{})[str(c["seed"])]=row
        print(name,flush=True)
    assert len(results)==96 and all(set(v)==set(map(str,SEEDS)) for v in results.values())
    totals={key:[np.sum([v[str(s)][key] for v in results.values()],axis=0).tolist() for s in SEEDS]
            for key in ("original","64.160","128.96")}
    atomic(out/"AUDIT.json",dict(training_only=True,independent=False,registration=seal,receipts=receipts,
        seed_order=SEEDS,metrics=["correct","generated","total"],totals=totals,rows=results))
    print(totals)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
