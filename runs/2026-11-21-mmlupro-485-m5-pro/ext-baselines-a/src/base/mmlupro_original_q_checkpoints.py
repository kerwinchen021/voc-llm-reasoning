"""Measure early numeric readout while retaining the Original70 native action."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc


CAPS = (160, 256)
ARMS = ("v60", "Q160", "Q256", "Original70")
PRICES = (None, 0., .0001, .00025, .0004, .0006, .001, .002)
PENALTIES = (20.,80.,240.)


def physical_checkpoints(backend, v60, scorer, known, rows, cap):
    queue, pending = [], []
    output=[]
    cue = backend.encode(
        "\n\nUse the calculation to pick one listed numerical value. Final answer: "+r"\boxed{"
    )
    for i,(p,row) in enumerate(zip(known,rows,strict=True)):
        raw=row["raw"]
        answer=raw.get("answer")
        record=dict(correct=int(row["correct"]),generated=row["output_tokens"],
                    submitted=row["input_tokens_submitted"],added_forward=False)
        output.append(record)
        if not answer or len(answer["token_ids"])<=cap:
            continue
        paid=answer["token_ids"][:cap]
        record["generated"] -= len(answer["token_ids"]) - cap
        values=options(p.question)
        continuation=(raw.get("continuation") or {}).get("token_ids",[])
        state=row["original_state"]
        if raw["action"]=="STOP":
            prefix=state["prompt"]+state["reasoning"]
        else:
            prefix=raw["intervention_prefix_token_ids"]
            if continuation:
                assert continuation==prefix[-len(continuation):]
        ctx=prefix+raw["finalization_token_ids"]+paid+cue
        token_values=[backend.encode(value+"}") for value in values]
        queue.append((ctx,token_values,values,0))
        pending.append(i)
    now=perf_counter()
    results=scorer(backend,queue)
    elapsed=perf_counter()-now
    for i,(value,gap,charged),case in zip(pending,results,queue,strict=True):
        ctx,tokens,_,_=case
        output[i].update(
            correct=int(v60.short.score(known[i],r"\boxed{"+value+"}")),
            generated=output[i]["generated"]+charged,
            submitted=output[i]["submitted"]+len(ctx)+len(tokens)*(max(map(len,tokens))-1),
            added_forward=True,value=value,margin=gap,
        )
    return output,elapsed


def evaluate(questions, hit, gen, submitted, folds):
    keys=list(questions)
    x=np.stack([features(questions[q]) for q in keys])
    paid=np.array(gen)
    names=sorted({questions[q]["category"] for q in keys})
    category=np.array([questions[q]["category"] for q in keys])
    add=np.stack([category==v for v in names],axis=1)
    designs={"question":x,"author_category_and_question":np.c_[x,add]}
    y=np.c_[
        (hit[:,:,1:]-hit[:,:,:1]).mean(axis=1),
        (paid[:,:,1:]-paid[:,:,:1]).mean(axis=1),
    ]
    ids=np.arange(len(folds))

    def choose(pred,price):
        if price is None:
            return np.zeros(len(pred),dtype=int)
        return np.argmax(np.c_[np.zeros(len(pred)),pred[:,:3]-price*pred[:,3:]],axis=1)

    def metrics(indices, selected):
        h=hit[indices,:,selected]
        g=paid[indices,:,selected]
        t=g+submitted[indices,:,selected]
        summary={}
        for j,seed in enumerate(SEEDS):
            original=hit[indices,j,3]
            original_gen=paid[indices,j,3]
            original_total=original_gen+submitted[indices,j,3]
            has_all_inputs=bool(np.isfinite(t[:,j]).all())
            summary[seed]=dict(
                n=len(indices),correct=int(h[:,j].sum()),original_correct=int(original.sum()),
                accuracy_delta_pp=float(100*(h[:,j]-original).mean()),
                generated_per_question=float(g[:,j].mean()),generated_saving_pct=float(100*(1-g[:,j].sum()/original_gen.sum())),
                total_per_question=float(t[:,j].mean()) if has_all_inputs else None,
                total_saving_pct=float(100*(1-t[:,j].sum()/original_total.sum())) if has_all_inputs else None,
                chosen=dict(zip(ARMS,np.bincount(selected,minlength=len(ARMS)).tolist())),
            )
        return summary

    report={}
    for title,matrix in designs.items():
        final=np.zeros(len(folds),dtype=int)
        selections={}
        for f in sorted(set(folds)):
            training,test=ids[folds!=f],ids[folds==f]
            candidates=[]
            for penalty in PENALTIES:
                oof=np.empty((len(training),y.shape[1]))
                inner_folds=folds[training]
                for inner in sorted(set(inner_folds)):
                    exclude=inner_folds==inner
                    keep=training[~exclude]
                    oof[exclude]=fit_ridge(matrix[keep],matrix[training[exclude]],y[keep],penalty)
                for price in PRICES:
                    comparison=metrics(training,choose(oof,price))
                    budget=min(state["generated_saving_pct"] for state in comparison.values())
                    if budget>=50:
                        candidates.append((min(v["accuracy_delta_pp"] for v in comparison.values()),budget,penalty,price))
            if candidates:
                _,_,penalty,price=max(candidates,key=lambda v:v[:2])
                final[test]=choose(fit_ridge(matrix[training],matrix[test],y[training],penalty),price)
                selections[int(f)]=dict(penalty=penalty,price=price)
        report[title]=dict(selected_by_fold=selections,nested=metrics(ids,final))
    report["fixed_math_category_route"]={
        arm: metrics(ids,np.where(category=="math",index,0))
        for index,arm in enumerate(ARMS[1:],start=1)
    }
    report["fixed_all_questions"]={arm:metrics(ids,np.full(len(ids),i)) for i,arm in enumerate(ARMS)}
    return report


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read,parent

    reference=root/"mmlupro-477-route-confirmation"
    source=root/"mmlupro-477-full-batch-development"
    a,b=(read(v/"AUDIT.json") for v in (reference,source))
    reg=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,reg)
    backend,router,bank=v60.gate.backend_for(REG,plan)
    assert router.sha256==portable_voc.Q_SHA
    scorer_file=Path(plan["scorer_path"])
    scorer=load_score_module(scorer_file)
    questions={r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    out=root/"mmlupro-original-q-checkpoints-development"
    (out/"batches").mkdir(parents=True,exist_ok=True)
    protocol=dict(registration=reg,runner=portable_voc.hash_file(Path(__file__)),
                  q_sha256=router.sha256,model_sha256=portable_voc.MODEL_SHA,
                  score_sha256=portable_voc.hash_file(scorer_file),caps=list(CAPS),
                  original_audit=portable_voc.hash_file(reference/"AUDIT.json"),
                  v60_audit=portable_voc.hash_file(source/"AUDIT.json"))
    status_path=out/"manifest.json"
    if status_path.exists():
        assert read(status_path)["registration"]==protocol
    status=dict(registration=protocol,status="running",started=utc(),states=0,target=954,errors=0)
    atomic(status_path,status)
    checked=defaultdict(dict); folds={}; receipts={}; times=defaultdict(float)
    try:
        for name,checksum in sorted(b["batch_hashes"].items()):
            p,q=reference/"batches"/name,source/"batches"/name
            assert portable_voc.hash_file(p)==a["verified_batches"][name]
            assert portable_voc.hash_file(q)==checksum
            control,short=read(p),read(q)
            ids,seed=control["ids"],control["seed"]
            assert (ids,seed)==(short["ids"],short["seed"])
            baseline=control["arms"]["original70"]["rows"]
            save=out/"batches"/name
            if not save.exists():
                measured={str(cap):physical_checkpoints(backend,v60,scorer,[bank[qid] for qid in ids],baseline,cap)
                          for cap in CAPS}
                atomic(save,dict(ids=ids,seed=seed,readouts=measured))
            observed=read(save)
            assert (observed["ids"],observed["seed"])==(ids,seed)
            receipts[name]=portable_voc.hash_file(save)
            for cap,(_,seconds) in observed["readouts"].items():
                times[(seed,cap)]+=seconds
            fold=sha256(("original-q-cap-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
            for i,(qid,long,fast) in enumerate(zip(ids,baseline,short["rows"],strict=True)):
                assert (long["problem_id"],long["seed"])==(qid,seed)==(fast["problem_id"],fast["seed"])
                assert parent.regrade(long,bank[qid])[0]==long["correct"]
                assert v60.short.score(bank[qid],fast["accepted"])==fast["correct"]
                reads=[observed["readouts"][str(cap)][0][i] for cap in CAPS]
                for record in reads:
                    if record["added_forward"]:
                        assert v60.short.score(bank[qid],r"\boxed{"+record["value"]+"}")==record["correct"]
                checked[qid][seed]=[(fast["correct"],fast["output_tokens"],None),
                                    *[(r["correct"],r["generated"],r["submitted"]) for r in reads],
                                    (long["correct"],long["output_tokens"],long["input_tokens_submitted"])]
                assert qid not in folds or folds[qid]==fold
                folds[qid]=fold
            status.update(states=status["states"]+len(ids),updated=utc())
            atomic(status_path,status)
            print(json.dumps({"states":status["states"],"target":954}),flush=True)
        assert status["states"]==954 and len(checked)==477
        columns=np.array([[checked[qid][s] for s in SEEDS] for qid in questions],dtype=float)
        # v60 reports submitted totals only at batch level. Keep missing per-item totals explicit.
        result=evaluate(questions,columns[:,:,:,0].astype(int),columns[:,:,:,1],columns[:,:,:,2],
                        np.array([folds[q] for q in questions]))
        atomic(out/"AUDIT.json",dict(registration=protocol,finished=utc(),batches=receipts,
             scope="Physical readout on exact prefixes of completed Original70 traces, with actual "
                   "native and intervention costs plus capped final output. Whole policies are "
                   "counterfactual replays. V60 costs per question exclude input-inclusive totals "
                   "where per-item submitted input was not recorded. The category diagnostic uses "
                   "author metadata not assumed available in deployment. No independent prompts accessed.",
             readout_component_seconds={str(k):v for k,v in times.items()},results=result))
        status["status"]="complete"
        print(json.dumps(result,indent=2))
    except BaseException as error:
        status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["updated"]=utc()
        atomic(status_path,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
