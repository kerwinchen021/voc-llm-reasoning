"""Compare author and normalized answer choices shown throughout a bounded trace."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from time import perf_counter

import numpy as np

from mmlupro_balanced_readout_development import label_logits
from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc


ARMS = ("author_labels", "normalized_labels", "author_direct")
LETTERS = "ABCDEFGHIJ"
ANSWER = re.compile(r"\\boxed\s*\{\s*([A-J])\s*\}|(?im:^[\s*]*(?:final\s+)?answer\s*:\s*\**\(?([A-J])\)?\b)")
PREFIX = 64
FINAL = 192


def prompt(question, display):
    stem = question.rsplit(" Answer choices are ", 1)[0]
    return stem + "\n\nChoices:\n" + "\n".join(f"{letter}. {option}" for letter,option in zip(LETTERS, display)) + (
        "\nChoose one letter. End with the letter in a box, for example " + r"\boxed{A}" + "."
    )


def measure(backend, v60, pairs, metadata, arm, labels):
    from voc_baseline.inference import derived_seed

    original = [options(p.question) for p,_ in pairs]
    pictured = [metadata[p.id]["author_options"] for p,_ in pairs] if arm.startswith("author") else original
    assert all(2<=len(a)==len(b)<=len(LETTERS) for a,b in zip(original,pictured,strict=True))
    augmented = [(replace(p,question=prompt(p.question,d)),s) for (p,s),d in zip(pairs,pictured,strict=True)]
    start = perf_counter()
    rows=[]
    if arm == "author_direct":
        contexts = [backend.prepare_control(p.question+"\nAnswer:") for p,_ in augmented]
        logits = label_logits(backend, contexts, labels)
        for (p,s), values, context, scores in zip(pairs,original,contexts,logits,strict=True):
            index = int(np.argmax(scores[:len(values)]))
            out = r"\boxed{"+values[index]+"}"
            rows.append(dict(id=p.id,seed=s,accepted=out,correct=int(v60.short.score(p,out)),
                             generated=1,submitted=len(context),decode_tokens=0,scored=True))
        return rows,perf_counter()-start

    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    meter=RequestLedger(backend)
    states=v60.checkpoint(meter,augmented,PREFIX)
    sampling=replace(backend.sampling,temperature=0.)
    contexts=[v60.short.complete_state_input(backend,state) for state in states]
    requests=[(context,FINAL,derived_seed(s,p.id,"front-choice-v1"),False,sampling)
              for (p,s),context in zip(pairs,contexts,strict=True)]
    completed=meter.generate_many(requests)
    pending=[]
    for i,((p,s),state,context,draw,values) in enumerate(zip(pairs,states,contexts,completed,original,strict=True)):
        matches=list(ANSWER.finditer(draw.text))
        letter=(matches[-1][1] or matches[-1][2]).upper() if matches else None
        index=LETTERS.index(letter) if letter is not None and letter in LETTERS else None
        generated=len(state.reasoning)+len(draw.token_ids)
        submitted=len(state.prompt)+len(context)
        record=dict(id=p.id,seed=s,generated=generated,submitted=submitted,
                    decode_tokens=len(draw.token_ids),index=index,scored=False)
        if index is None or index>=len(values):
            end=draw.token_ids[:-1] if draw.finish_reason=="eos" else draw.token_ids
            readout=context+end+backend.encode("\nChoose the answer letter. Answer:")
            pending.append((i,readout))
        rows.append(record)

    if pending:
        logits=label_logits(backend,[x for _,x in pending],labels)
        for (i,context),scores in zip(pending,logits,strict=True):
            rows[i].update(index=int(np.argmax(scores[:len(original[i])])),
                           submitted=rows[i]["submitted"]+len(context),
                           generated=rows[i]["generated"]+1,scored=True)
    for row,(p,_),values in zip(rows,pairs,original,strict=True):
        row["accepted"]=r"\boxed{"+values[row["index"]]+"}"
        row["correct"]=int(v60.short.score(p,row["accepted"]))
    assert sum(r["generated"] for r in rows)==meter.generated+len(pending)
    assert sum(r["submitted"] for r in rows)==meter.submitted+sum(len(x) for _,x in pending)
    return rows,perf_counter()-start


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read,parent

    original=root/"mmlupro-477-route-confirmation"
    standard=root/"mmlupro-477-full-batch-development"
    a,b=(read(p/"AUDIT.json") for p in (original,standard))
    group=lambda k:k.split("-",1)[0]
    groups=sorted({group(k) for k in a["verified_batches"] if int(group(k))<59},
                  key=lambda g:sha256(("front-choice-v1|"+g).encode()).hexdigest())[:16]
    names=sorted(k for k in a["verified_batches"] if group(k) in groups)
    assert len(names)==32
    source=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,source)
    backend,router,problems=v60.gate.backend_for(REG,plan)
    metadata={o["id"]:o for o in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    assert router.sha256==portable_voc.Q_SHA
    encoded=[backend.encode(" "+letter) for letter in LETTERS]
    assert all(len(v)==1 for v in encoded)
    labels=[v[0] for v in encoded]
    out=root/"mmlupro-front-choice-development"
    (out/"batches").mkdir(parents=True,exist_ok=True)
    protocol=dict(registration=source,groups=groups,runner=portable_voc.hash_file(Path(__file__)),
                  scorer_sha256=portable_voc.hash_file(Path(sys.modules[label_logits.__module__].__file__)),
                  q_sha256=router.sha256,model_sha256=portable_voc.MODEL_SHA,
                  control_sha256=portable_voc.hash_file(original/"AUDIT.json"),
                  incumbent_sha256=portable_voc.hash_file(standard/"AUDIT.json"),
                  arms=list(ARMS),native_cap=PREFIX,answer_cap=FINAL)
    manifest=out/"manifest.json"
    if manifest.exists():
        assert read(manifest)["registration"]==protocol
    status=dict(registration=protocol,started=utc(),status="running",states=0,target=256,errors=0)
    atomic(manifest,status)
    observations={seed:[] for seed in SEEDS}
    receipts={}
    try:
        for name in names:
            p,q=original/"batches"/name,standard/"batches"/name
            assert portable_voc.hash_file(p)==a["verified_batches"][name]
            assert portable_voc.hash_file(q)==b["batch_hashes"][name]
            long,short=read(p),read(q)
            ids,seed=long["ids"],long["seed"]
            assert (ids,seed)==(short["ids"],short["seed"]) and len(ids)==8
            batch=[(problems[qid],seed) for qid in ids]
            save=out/"batches"/name
            if not save.exists():
                order=list(ARMS)
                random.Random("front-choice-v1:"+name).shuffle(order)
                measured={arm:measure(backend,v60,batch,metadata,arm,labels) for arm in order}
                atomic(save,dict(ids=ids,seed=seed,order=order,arms=measured))
            measured=read(save)
            assert (measured["ids"],measured["seed"])==(ids,seed)
            receipts[name]=portable_voc.hash_file(save)
            reference=long["arms"]["original70"]
            for qid,row,v in zip(ids,reference["rows"],short["rows"],strict=True):
                assert (qid,seed)==(row["problem_id"],row["seed"])==(v["problem_id"],v["seed"])
                assert parent.regrade(row,problems[qid])[0]==row["correct"]
                assert v60.short.score(problems[qid],v["accepted"])==v["correct"]
            metrics=np.empty((2+len(ARMS),5))
            for i,old in enumerate((reference,short)):
                metrics[i]=[sum(r["correct"] for r in old["rows"]),old["generated"],old["submitted"],old["wall"],0]
            for i,arm in enumerate(ARMS,start=2):
                rows,elapsed=measured["arms"][arm]
                for qid,row in zip(ids,rows,strict=True):
                    assert (row["id"],row["seed"])==(qid,seed)
                    assert row["correct"]==v60.short.score(problems[qid],row["accepted"])
                metrics[i]=[sum(row["correct"] for row in rows),sum(row["generated"] for row in rows),
                            sum(row["submitted"] for row in rows),elapsed,sum(row["scored"] for row in rows)]
            observations[seed].append(metrics)
            status.update(states=status["states"]+len(ids),updated=utc())
            atomic(manifest,status)
            print(json.dumps({k:status[k] for k in ("states","target")}),flush=True)

        assert status["states"]==256
        results={}
        for seed,rows in observations.items():
            block=np.array(rows)
            baseline,*arms=block.sum(axis=0)
            samples=np.random.default_rng(103859).integers(len(block),size=(10000,len(block)))
            results[seed]={}
            for i, (arm, totals) in enumerate(zip(("v60",*ARMS),arms,strict=True),start=1):
                hits,gen,submitted,wall,score=totals
                delta=(block[samples,i,0]-block[samples,0,0]).sum(axis=1)*100/128
                results[seed][arm]=dict(
                    correct=int(hits),original_correct=int(baseline[0]),
                    accuracy_delta_pp=(hits-baseline[0])*100/128,paired_ci95_pp=np.quantile(delta,[.025,.975]).tolist(),
                    generated_per_question=gen/128,generated_saving_pct=100*(1-gen/baseline[1]),
                    total_per_question=(gen+submitted)/128,total_saving_pct=100*(1-(gen+submitted)/sum(baseline[1:3])),
                    seconds_per_question=wall/128,baseline_seconds_per_question=baseline[3]/128,scored=int(score),
                )
        result=dict(registration=protocol,scope="Randomized physical arms on complete development batches among "
                    "477 previously exposed MMLU-Pro questions. Author choices remain in their original order. "
                    "Logit readout conservatively charges the selected label token. Original70 and v60 were "
                    "measured in previous windows. No independent confirmation questions were accessed.",
                    by_seed=results,batches=receipts,finished=utc())
        atomic(out/"AUDIT.json",result)
        status["status"]="complete"
        print(json.dumps(results,indent=2))
    except BaseException as error:
        status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["updated"]=utc()
        atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
