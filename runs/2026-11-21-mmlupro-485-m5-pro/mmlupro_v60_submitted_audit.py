"""Recover per-state submitted inputs and require exact reconciliation to the measured batches."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from tokenizers import Tokenizer

from mmlupro_original_q_checkpoints import ARMS, CAPS, evaluate
from mmlupro_route_confirmation import REG, SEEDS
import portable_voc


def recover(row, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def context(state):
        end = "\n\n" if state["finish_reason"]=="think_end" else "\n</think>\n\n"
        return len(state["prompt"])+len(state["reasoning"])+len(encode(end))

    count = len(row["state"]["prompt"])
    answer = row.get("answer")
    if answer:
        count += context(row["state"])
    bounded = row.get("bounded_restart")
    if bounded:
        count += len(bounded["state"]["prompt"])
        if bounded["answer"]:
            count += context(bounded["state"])
    if row.get("repair"):
        assert answer
        count += (context(row["state"])+len(answer["token_ids"])-int(answer["finish_reason"]=="eos")
                  +len(encode("\n\nFinal numerical answer: "+r"\boxed{")))
    for stage in ("restart","fallback"):
        value=row.get(stage)
        if value:
            count += len(value["state"]["prompt"])
            if value["raw"]:
                count += value["raw"]["cost"]["input_tokens_submitted"]
    if row.get("late_readout"):
        count += row["late_readout"]["submitted"]
    return count


def read(path):
    return json.loads(path.read_text())


def audit_v60(root):
    folder = root/"mmlupro-477-full-batch-development"
    source=read(folder/"AUDIT.json")
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    expanded={}
    for name,expected in source["batch_hashes"].items():
        file=folder/"batches"/name
        assert portable_voc.hash_file(file)==expected
        batch=read(file)
        expanded[name]=[recover(row,tokenizer) for row in batch["rows"]]
        assert sum(expanded[name])==batch["submitted"],name
    return expanded


def budget_bound(hits, tokens, groups):
    names, membership = np.unique(groups, return_inverse=True)
    grouped_hits = np.zeros((len(names),len(SEEDS),len(ARMS)))
    grouped_tokens = grouped_hits.copy()
    np.add.at(grouped_hits,membership,hits)
    np.add.at(grouped_tokens,membership,tokens)
    size=len(names)*len(ARMS)
    each=np.repeat(np.eye(len(names)),len(ARMS),axis=1)
    correctness=grouped_hits.transpose(1,0,2).reshape(len(SEEDS),size)
    budget=grouped_tokens.transpose(1,0,2).reshape(len(SEEDS),size)
    baseline_correct=hits[:,:,-1].sum(axis=0)
    baseline_tokens=tokens[:,:,-1].sum(axis=0)
    improvement=int(np.ceil(len(hits)*.001))
    limits=LinearConstraint(
        np.vstack((each,correctness,budget)),
        np.r_[np.ones(len(names)),baseline_correct+improvement,[-np.inf]*len(SEEDS)],
        np.r_[np.ones(len(names)),[np.inf]*len(SEEDS),.5*baseline_tokens],
    )
    solution=milp(budget.sum(axis=0),integrality=np.ones(size),
                  bounds=Bounds(np.zeros(size),np.ones(size)),constraints=limits,
                  options={"time_limit":15.})
    report={"status":int(solution.status),"message":solution.message,"groups":len(names)}
    if solution.x is not None:
        action=np.argmax(solution.x.reshape(len(names),len(ARMS)),axis=1)
        decision=action[membership]
        selected=hits[np.arange(len(hits)),:,decision].sum(axis=0)
        spent=tokens[np.arange(len(hits)),:,decision].sum(axis=0)
        assert np.all(selected>=baseline_correct+improvement) and np.all(spent<=.5*baseline_tokens)
        report.update(correct=dict(zip(SEEDS,selected.tolist())),
                      generated_saving_pct=dict(zip(SEEDS,(100*(1-spent/baseline_tokens)).tolist())),
                      chosen=dict(zip(ARMS,np.bincount(decision,minlength=len(ARMS)).tolist())))
        if len(names)<20:
            report["by_category"]={name:ARMS[i] for name,i in zip(names,action,strict=True)}
    return report


def finish(root):
    from hashlib import sha256

    short=root/"mmlupro-477-full-batch-development"
    reference=root/"mmlupro-477-route-confirmation"
    checkpoint=root/"mmlupro-original-q-checkpoints-development"
    audit=read(checkpoint/"AUDIT.json")
    assert read(checkpoint/"manifest.json")["status"]=="complete"
    a,b=read(reference/"AUDIT.json"),read(short/"AUDIT.json")
    rebuilt=audit_v60(root)
    cohort={r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    rows={q:{} for q in cohort}; folds={}
    for name,checksum in audit["batches"].items():
        files=[f/"batches"/name for f in (reference,short,checkpoint)]
        assert [portable_voc.hash_file(f) for f in files]==[a["verified_batches"][name],b["batch_hashes"][name],checksum]
        base,v60,late=map(read,files)
        ids,seed=base["ids"],base["seed"]
        assert (ids,seed)==(v60["ids"],v60["seed"])==(late["ids"],late["seed"])
        fold=sha256(("original-q-cap-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        control=base["arms"]["original70"]["rows"]
        for index,qid in enumerate(ids):
            old=control[index]; fast=v60["rows"][index]
            cap=[late["readouts"][str(v)][0][index] for v in CAPS]
            rows[qid][seed]=[(fast["correct"],fast["output_tokens"],rebuilt[name][index]),
                           *[(item["correct"],item["generated"],item["submitted"]) for item in cap],
                           (old["correct"], old["output_tokens"],old["input_tokens_submitted"])]
            folds[qid]=fold
    data=np.array([[rows[qid][s] for s in SEEDS] for qid in cohort],dtype=int)
    results=evaluate(cohort,data[:,:,:,0],data[:,:,:,1],data[:,:,:,2],np.array([folds[k] for k in cohort]))
    for design in ("question","author_category_and_question"):
        folds_by_name={str(fold):value for fold,value in results[design]["selected_by_fold"].items()}
        assert folds_by_name==audit["results"][design]["selected_by_fold"],design
        for seed in SEEDS:
            primary=audit["results"][design]["nested"][str(seed)]
            audited=results[design]["nested"][seed]
            assert all(primary[key]==audited[key] for key in primary if not key.startswith("total_")),(design,seed)
    record=dict(
        by_route=results,source_sha256=portable_voc.hash_file(checkpoint/"AUDIT.json"),
        v60_submitted_reconciled_batches=len(rebuilt),
        hindsight_capability={
            "by_question":budget_bound(data[:,:,:,0],data[:,:,:,1],np.arange(len(cohort))),
            "by_category":budget_bound(data[:,:,:,0],data[:,:,:,1],[v["category"] for v in cohort.values()]),
        },
        scope="Replay with original native-action ledgers and measured early readout inputs. "
              "Reconstructed per-question v60 submitted tokens reconcile exactly to each measured "
              "batch; adaptive end-to-end timing still requires online validation.",
    )
    target=checkpoint/"INPUT_INCLUSIVE_REPLAY.json"
    tmp=target.with_suffix(".next")
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(target)
    print(json.dumps({k:results[k] for k in ("question","fixed_math_category_route")},indent=2))


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)>2 and sys.argv[2]=="validate-v60":
        costs=audit_v60(root)
        print("Exact reconciliation:",len(costs),"batches",sum(map(len,costs.values())),"states")
    else:
        finish(root)
