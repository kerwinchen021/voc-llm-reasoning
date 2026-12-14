"""Measure a position-balanced judge of an initial answer and a proposed correction."""

import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_balanced_readout_development import label_logits
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_route_confirmation import REG, options
import portable_voc


STYLES = ("values_only", "calculations")


def cases(backend, problem, trace, correction):
    values = options(problem.question)
    old = proposal(trace["accepted"], values)
    new = correction["choice"]
    if old is None or new is None or old == new:
        return None
    messages = {}
    trails = [(old, trace["answer"]["text"]), (new, correction["text"])]
    for style in STYLES:
        messages[style] = []
        for pair in (trails, trails[::-1]):
            sections = [problem.question, "Choose the value that satisfies the problem. Answer with A or B."]
            for label, (value, calculation) in zip("AB", pair, strict=True):
                sections.append(f"Option {label}: {value}")
                if style == "calculations":
                    sections.append(f"Proposed calculation for {label}:\n{calculation}")
            rendered = backend.prepare_control("\n\n".join(sections)) + backend.encode("Answer letter:")
            messages[style].append(rendered)
    return messages


def measure(backend, tokens, ids, bank, source, correction):
    results = {arm: [None]*len(ids) for arm in ARMS}
    times = dict.fromkeys(STYLES,0.)
    for arm in ARMS:
        prompts = {style: [] for style in STYLES}
        output = []
        for i,(qid,row,alt) in enumerate(zip(ids,source["rows"],correction["arms"][arm][0],strict=True)):
            if (row["answer"] or {}).get("finish_reason") in (None,"length") or alt is None:
                continue
            messages = cases(backend,bank[qid],row,alt)
            if messages is None:
                continue
            output.append(i)
            for style in STYLES:
                prompts[style].extend(messages[style])
            results[arm][i] = {style: {} for style in STYLES}
        for style in STYLES:
            if not prompts[style]:
                continue
            start = perf_counter()
            scores = label_logits(backend,prompts[style],tokens)
            times[style] += perf_counter()-start
            assert scores.shape==(2*len(output),2) and np.isfinite(scores).all()
            for j,i in enumerate(output):
                forward = float(scores[2*j,1]-scores[2*j,0])
                backward = float(scores[2*j+1,0]-scores[2*j+1,1])
                results[arm][i][style] = dict(forward=forward,backward=backward,
                    submitted=len(prompts[style][2*j])+len(prompts[style][2*j+1]),generated=2)
    return results,times


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    primary = root/"mmlupro-477-full-batch-development"
    correction = root/"mmlupro-bounded-correction-development"
    resume = root/"mmlupro-draft-actions-development"
    output = root/"mmlupro-uncapped-judge-development"
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest = output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registration=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,registration)
        protocol=dict(registration=registration, runner=portable_voc.hash_file(Path(__file__)),
                      model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA, styles=list(STYLES),
                      inputs={p.name:portable_voc.hash_file(p/"AUDIT.json") for p in (primary,correction,resume)},
                      scorer=portable_voc.hash_file(Path(label_logits.__code__.co_filename)))
        started=utc()
        if manifest.exists():
            previous=read(manifest)
            assert previous["registration"]==protocol
            started=previous["started"]
        status=dict(registration=protocol,status="running",started=started,states=0,target=954,
                    disputes=dict.fromkeys(ARMS,0),errors=0)
        atomic(manifest,status)
        try:
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            tokens=[backend.encode(" "+label) for label in "AB"]
            assert all(len(row)==1 for row in tokens)
            tokens=[row[0] for row in tokens]
            a,b=(read(p/"AUDIT.json") for p in (primary,correction))
            checksums={}
            for name,digest in sorted(a["batch_hashes"].items()):
                p, c=(folder/"batches"/name for folder in (primary,correction))
                source_hash, correction_hash = digest,b["batches"][name]
                assert [portable_voc.hash_file(path) for path in (p,c)]==[source_hash,correction_hash]
                old,cor=read(p),read(c)
                ids,seed=old["ids"],old["seed"]
                assert (ids,seed)==(cor["ids"],cor["seed"])
                save=output/"batches"/name
                if not save.exists():
                    result,times=measure(backend,tokens,ids,bank,old,cor)
                    atomic(save,dict(ids=ids,seed=seed,source=source_hash,correction=correction_hash,
                                     arms=result,seconds=times))
                cached=read(save)
                assert (cached["ids"],cached["seed"],cached["source"],cached["correction"])==(ids,seed,source_hash,correction_hash)
                for arm in ARMS:
                    status["disputes"][arm]+=sum(v is not None for v in cached["arms"][arm])
                status.update(states=status["states"]+len(ids),updated=utc())
                checksums[name]=portable_voc.hash_file(save)
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","disputes")}),flush=True)
            assert status["states"]==status["target"]
            atomic(output/"ACQUISITION.json",dict(registration=protocol,batches=checksums,
                   states=status["states"],disputes=status["disputes"],finished=utc()))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
