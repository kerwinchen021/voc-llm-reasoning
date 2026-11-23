"""Test a retrieved, regraded worked example with the frozen reasoner and Original70 Q."""

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS, late_choice
from short_finalizer_adapter import MATHBENCH, question_group, registered_cohort
from voc_baseline.grading import grade_answer
import portable_voc


WORD = re.compile(r"[a-z]{2,}|(?:\d+[.,]?\d*)+")


def terms(text):
    stem = text.split(" Answer choices are ", 1)[0].casefold()
    words = ["#" if token[0].isdigit() else token for token in WORD.findall(stem)]
    return Counter(words + [" ".join(pair) for pair in zip(words,words[1:])])


def bank(root):
    training = root / "mmlupro-short-finalizer-adapter-development"
    receipt = json.loads((training/"TRAINING_DATA_AUDIT.json").read_text())
    file = training/"train.json"
    assert portable_voc.hash_file(file) == receipt["splits"]["train"]["sha256"]
    sources = {}
    for reg in (MATHBENCH,portable_voc.MATH,portable_voc.CROSS):
        _,content = registered_cohort(reg)
        sources.update(content)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    examples = []
    for row in json.loads(file.read_text()):
        if row["output_tokens"] > 160:
            continue
        qid = row["problem_id"]
        q = sources[qid]
        answer = tokenizer.decode(row["ids"][row["offset"]:],skip_special_tokens=True).strip()
        stem = q["question"].split(" Answer choices are ",1)[0]
        if len(stem)>850 or not grade_answer(answer,q["answer"],q["grader"]).correct:
            continue
        examples.append((qid,question_group(q["question"]),stem,answer,terms(stem)))
    assert len(examples)>=80
    return examples, portable_voc.hash_file(file)


def select(questions, examples):
    df = Counter(term for *_,counts in examples for term in counts)
    idf = {k:1+np.log((len(examples)+1)/(v+1)) for k,v in df.items()}

    def weights(counts):
        vector={k:(1+np.log(n))*idf[k] for k,n in counts.items() if k in idf}
        norm=np.sqrt(sum(v*v for v in vector.values()))
        return {k:v/norm for k,v in vector.items()} if norm else {}

    keys=[(row,weights(row[-1])) for row in examples]
    selected={}
    for qid,problem in questions.items():
        group=question_group(problem.question)
        x=weights(terms(problem.question))
        candidates=[(sum(x.get(k,0)*v for k,v in y.items()),item[0],item) for item,y in keys
                    if item[0]!=qid and item[1]!=group]
        score,_,(eid,_,stem,answer,_) = max(candidates,key=lambda row:row[:2])
        prompt=f"Worked example for a different problem.\n{stem}\nSolution: {answer}\n\nNow solve this problem using its own quantities.\n"
        selected[qid]=(eid,score,prompt)
    return selected


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read,parent
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    prior=root/"mmlupro-477-route-confirmation"
    short=root/"mmlupro-477-full-batch-development"
    baseline, incumbent = (read(p/"AUDIT.json") for p in (prior,short))
    group=lambda n:n.split("-",1)[0]
    groups=sorted({group(name) for name in incumbent["batch_hashes"] if int(group(name))<59},
                  key=lambda name:sha256(("retrieval-terminal-v1|"+name).encode()).hexdigest())[:16]
    names=sorted(n for n in incumbent["batch_hashes"] if group(n) in groups)
    assert len(names)==32
    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    reference,bank_sha=bank(root)
    backend,router,problems=v60.gate.backend_for(REG,plan)
    assert router.sha256==portable_voc.Q_SHA
    scorer=load_score_module(Path(plan["scorer_path"]))
    retrieval=select(problems,reference)
    out=root/"mmlupro-retrieved-example-development"
    (out/"batches").mkdir(exist_ok=True,parents=True)
    manifest=out/"manifest.json"
    frozen=dict(registration=lock,runner=portable_voc.hash_file(Path(__file__)),bank_sha256=bank_sha,groups=groups,
                q_sha256=router.sha256,base_model_sha256=portable_voc.MODEL_SHA,
                reference=portable_voc.hash_file(prior/"AUDIT.json"),
                incumbent=portable_voc.hash_file(short/"AUDIT.json"))
    if manifest.exists():
        assert read(manifest)["registration"]==frozen
    status=dict(registration=frozen,states=0,target=256,status="running",errors=0,started=utc())
    atomic(manifest,status)
    totals=defaultdict(list); hashes={}
    try:
        for name in names:
            x,y=prior/"batches"/name,short/"batches"/name
            assert portable_voc.hash_file(x)==baseline["verified_batches"][name]
            assert portable_voc.hash_file(y)==incumbent["batch_hashes"][name]
            old,base=read(x),read(y)
            ids,seed=old["ids"],old["seed"]
            assert (ids,seed)==(base["ids"],base["seed"])
            path=out/"batches"/name
            if not path.exists():
                examples=[retrieval[q][:2] for q in ids]
                with_demo=[(replace(problems[q],question=retrieval[q][2]+problems[q].question),seed) for q in ids]
                meter=RequestLedger(backend)
                start=perf_counter()
                states=v60.checkpoint(meter,with_demo,64)
                answers=v60.decode(meter,with_demo,states,0.,v60.FIRST_CAP,plan["phase"])
                rows=v60.candidate(meter,router,with_demo,states,answers,plan["locked_v60_arm"])
                ins,outs=late_choice(backend,v60.short,with_demo,states,rows,scorer)
                wall=perf_counter()-start
                assert meter.generated+outs==sum(r["output_tokens"] for r in rows)
                atomic(path,dict(ids=ids,seed=seed,examples=examples,rows=rows,
                                 generated=meter.generated+outs,submitted=meter.submitted+ins,wall=wall))
            record=read(path)
            assert (record["ids"],record["seed"])==(ids,seed)
            stages=[old["arms"]["original70"],base,record]
            block=[]
            for i,arm in enumerate(stages):
                hits=0
                for q,row in zip(ids,arm["rows"],strict=True):
                    value=parent.regrade(row,problems[q])[0] if i==0 else v60.short.score(problems[q],row["accepted"])
                    assert value==row["correct"] and sum(row["ledger"].values())==row["output_tokens"]
                    hits+=int(value)
                block.append([hits,arm["generated"],arm["submitted"],arm["wall"]])
            totals[seed].append(block)
            hashes[name]=portable_voc.hash_file(path)
            status.update(states=status["states"]+len(ids),updated=utc())
            atomic(manifest,status)
            print(json.dumps({"states":status["states"],"target":256}),flush=True)
        assert status["states"]==256
        report={}
        for seed in SEEDS:
            sample=np.array(totals[seed])
            control,short_path,candidate=sample.sum(axis=0)
            draws=np.random.default_rng(103711).integers(16,size=(10000,16))
            delta=(sample[draws,2,0]-sample[draws,0,0]).sum(axis=1)*100/128
            report[seed]=dict(questions=128,original_correct=int(control[0]),v60_correct=int(short_path[0]),
                              retrieved_correct=int(candidate[0]),delta_pp=float((candidate[0]-control[0])*100/128),
                              paired_ci95_pp=np.quantile(delta,[.025,.975]).tolist(),
                              generated_saving_pct=100*(1-candidate[1]/control[1]),
                              total_saving_pct=100*(1-sum(candidate[1:3])/sum(control[1:3])),
                              original_seconds_per_question=control[3]/128,retrieved_seconds_per_question=candidate[3]/128)
        atomic(out/"AUDIT.json",dict(frozen=frozen,by_seed=report,batches=hashes,finished=utc(),
             scope="Physical development on 128 fixed questions from the exposed MMLU-Pro 477 panel. "
                   "Only previously regraded correct worked answers from disjoint historical pools are retrieved. "
                   "Model weights and Original70 Q are fixed. Charge all demonstration inputs. "
                   "Archived comparator timings come from their own windows."))
        status["status"]="complete"
        print(json.dumps(report,indent=2))
    except BaseException as error:
        status.update(errors=1,status="interrupted",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["updated"]=utc()
        atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
