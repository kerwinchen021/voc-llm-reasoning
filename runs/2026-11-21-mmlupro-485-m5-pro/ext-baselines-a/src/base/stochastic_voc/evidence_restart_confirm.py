"""Register the larger cross-benchmark panel and audit its output-cost predictions."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from stochastic_voc import evidence_restart as run
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_controller.pipeline import read_jsonl, settings


DEV_OUT=Path("outputs/stochastic-evidence-restart-v24-development-metal")
DEV_REG=run.ROOT/"development"/"REGISTRATION.json"
REG=run.ROOT/"mixed224"/"REGISTRATION.json"
FORECAST=run.ROOT/"OUTPUT_COST_FORECAST.json"
TEST_OUT=Path("outputs/stochastic-evidence-restart-v24-mixed224-metal")


def fit(question,value,strength):
    x=np.asarray([short.feature_vector(t) for t in question])
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-6)
    z=np.c_[np.ones(len(x)),(x-center)/scale]
    beta=(np.asarray([value.mean(),0.,0.]) if strength is None else
          np.linalg.solve(z.T@z+np.diag([0,strength,strength]),z.T@value))
    return dict(mean=center.tolist(),scale=scale.tolist(),beta=beta.tolist(),ridge=strength)


def prediction(model,question):
    x=short.feature_vector(question)
    target=np.r_[1.,(x-model["mean"])/model["scale"]]
    return max(1.,float(target@model["beta"]))


def register():
    dev=verify_inputs(DEV_REG,digest(DEV_REG))
    m=json.loads((DEV_OUT/"manifest.json").read_text())
    assert m["status"]=="complete" and m["states"]==256
    lock=json.loads(run.FROZEN.read_text())
    corpus={r["id"]:r["question"] for r in read_jsonl(DEV_REG.with_name("cohort.jsonl"))}
    development=[r for b in read_jsonl(DEV_OUT/"batches.jsonl") for r in b["arms"][lock["arm"]]["rows"]]
    groups=sorted(corpus,key=lambda q:sha256(("restart-cost|"+q).encode()).digest())
    folds={q:i%5 for i,q in enumerate(groups)}
    values=np.asarray([r["output_tokens"] for r in development])
    scores=[]
    for ridge in (None,12.,48.,192.):
        estimated=np.empty(len(development))
        for fold in range(5):
            train=np.asarray([folds[r["problem_id"]]!=fold for r in development])
            words=[corpus[r["problem_id"]] for r,t in zip(development,train,strict=True) if t]
            coefficients=fit(words,values[train],ridge)
            estimated[~train]=[prediction(coefficients,corpus[r["problem_id"]])
                               for r,t in zip(development,train,strict=True) if not t]
        error=float(np.abs(estimated-values).sum()/values.sum())
        scores.append((error,ridge))
    minimum,ridge=min(scores,key=lambda s:s[0])
    model=fit([corpus[r["problem_id"]] for r in development],values,ridge)
    model.update(questions=len(groups),folds=5,oof_wape=minimum,
                 development_evidence_sha256=digest(DEV_OUT/"batches.jsonl"))
    write(FORECAST,model)
    file_a=run.ROOT.with_name(run.JOB+"-asdiv-slate")/"cohort96.jsonl"
    file_g=run.ROOT.with_name(run.JOB+"-allarith-slate")/"cohort128.jsonl"
    rows=[]
    for f,expected,number in ((file_a,"asdiv:heldout:",96),(file_g,"cogcomp:allarith:",128)):
        items=read_jsonl(f)
        ids=[r["id"] for r in items]
        assert len(ids)==len(set(ids))==number and all(q.startswith(expected) for q in ids)
        assert ids==json.loads(f.with_name("EXPOSURE_AUDIT.json").read_text())["ids"]
        rows.extend(items)
    ids=[row["id"] for row in rows]
    assert len(set(ids))==224 and not set(ids)&set(groups)
    dest=REG.parent
    dest.mkdir(exist_ok=False)
    cohort=dest/"cohort.jsonl"
    cohort.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    cfg=json.loads(DEV_REG.with_name("run.json").read_text())
    cfg["seeds"]=list(run.TEST_SEEDS)
    cfg["data"]["path"]=cohort.name
    write(dest/"run.json",cfg)
    write(dest/"controller.json",json.loads(DEV_REG.with_name("controller.json").read_text()))
    paths={p for p in dev["sha256"] if p.endswith(".py")}
    paths.update(map(str,(file_a,file_g,file_a.with_name("EXPOSURE_AUDIT.json"),file_g.with_name("EXPOSURE_AUDIT.json"),
                cohort,dest/"run.json",dest/"controller.json",DEV_REG,run.FROZEN,FORECAST,
                Path(dev["original"]["path"]),Path(__file__).resolve().relative_to(Path.cwd()))))
    plan=dict(job=run.JOB,created_utc=utc(),development=False,ids=ids,seeds=list(run.TEST_SEEDS),
        original=dev["original"],arms=list(run.TEST_ARMS),selected=lock["arm"],
        strata={"ASDiv":96,"AllArith":128},
        test_split_exhaustion="The recorded exposure inventory leaves 0 usable GSM8K test and 11 train questions "
                              "under the existing selection protocol. Use the authors' pinned AllArith subset and "
                              "preserve the sealed test panel.",
        reserved_confirmation80_opened=False,weights_frozen=True,
        analysis="Bootstrap eight-question blocks with both seeds. In the combined analysis, retain dataset sizes.",
        sha256={p:digest(p) for p in sorted(paths)})
    write(REG,plan)
    print(json.dumps(dict(questions=len(ids),strata=plan["strata"],selected=lock["arm"],forecast_oof_wape=minimum)))


def audit():
    plan=verify_inputs(REG,digest(REG))
    result=json.loads((TEST_OUT/"AUDIT.json").read_text())
    assert result["panels"]["AllArith"]["questions"]==plan["strata"]["AllArith"]
    cfg,_=settings(REG.with_name("controller.json"))
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    cost=json.loads(FORECAST.read_text())
    per={key:[] for key in ("ASDiv","AllArith","combined")}
    transitions={key:Counter() for key in per}
    for batch in read_jsonl(TEST_OUT/"batches.jsonl"):
        a=batch["arms"]
        for new,legacy,original in zip(a["candidate"]["rows"],a["v58"]["rows"],a["original70"]["rows"],strict=True):
            assert new["problem_id"]==legacy["problem_id"]==original["problem_id"]
            assert new["seed"]==legacy["seed"]==original["seed"]
            q=bank[new["problem_id"]]
            answer=original["raw"]["answer"]
            assert original["correct"]==short.score(q,answer["text"] if answer else "")
            assert original["ledger"]["prefix"]==len(original["original_state"]["reasoning"])
            assert original["ledger"]["first"]==original["raw"]["cost"]["generated_tokens"]
            key="ASDiv" if q.id.startswith("asdiv:") else "AllArith"
            forecast=prediction(cost,q.question)
            for field in (key,"combined"):
                per[field].append((forecast,new["output_tokens"]))
                t=transitions[field]
                t["corrected_vs_v58"]+=int(new["correct"] and not legacy["correct"])
                t["harmed_vs_v58"]+=int(not new["correct"] and legacy["correct"])
                if new["bounded_restart"]:
                    t["restart_attempts"]+=1
                    t["restart_correct"]+=int(new["route"]=="bounded_restart" and new["correct"])
                    t["restart_output_tokens"]+=new["ledger"]["bounded_restart"]
    summary={}
    for k,values in per.items():
        estimate,actual=np.asarray(values).T
        summary[k]=dict(questions=len(values)//2,estimate=float(estimate.mean()),
                        observed=float(actual.mean()),wape=float(np.abs(estimate-actual).sum()/actual.sum()),
                        transitions=dict(transitions[k]))
    assert summary["combined"]["questions"]==224==result["questions"]==len(plan["ids"])
    write(TEST_OUT/"COST_AUDIT.json",dict(scope=summary,forecast_sha256=digest(FORECAST),
          result_sha256=digest(TEST_OUT/"AUDIT.json")))
    print(json.dumps(summary,indent=2))


def execute():
    run.collect(REG,TEST_OUT)
    with redirect_stdout(StringIO()):
        run.audit(REG,TEST_OUT)
    path=TEST_OUT/"AUDIT.json"
    result=json.loads(path.read_text())
    result["panels"]["AllArith"]=result["panels"].pop("GSM8K")
    assert result["panels"]["AllArith"]["questions"]==128
    write(path,result)
    print(json.dumps(result["panels"],indent=2),flush=True)
    audit()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","audit","run"))
    arguments=parser.parse_args()
    {"register":register,"audit":audit,"run":execute}[arguments.mode]()
