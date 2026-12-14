"""Measure structured symbolic decoding with only supplied numerical operands."""

import ast
from dataclasses import asdict, replace
import fcntl
from fractions import Fraction
import json
from pathlib import Path
from string import ascii_uppercase
import sys
from time import perf_counter

from mmlupro_exact_correction import TEMPERATURE, evaluate, roots, stem
from mmlupro_route_confirmation import REG, options
from voc_baseline.grading import numeric_value
import portable_voc


CAP=20
PLAN_CAP=48
ARMS=("formula","plan_then_formula")
CONSTANTS={"u":Fraction(1),"v":Fraction(2),"w":Fraction(100),"z":Fraction(0)}
JOB="mmlupro-grounded-decode-v1"


def bindings(question):
    quantities=sorted(roots(question))
    return dict(zip(ascii_uppercase,quantities))


class ExpressionSampler:
    """Mask each token to the terminals allowed by the current expression state."""

    def __init__(self, backend, names):
        import mlx.core as mx

        self.mx=mx
        self.symbols=[*names,*CONSTANTS,"+","-","*","/","(",")","END"]
        encoded=[backend.encode(" "+name) for name in self.symbols[:-1]]
        assert all(len(value)==1 for value in encoded)
        self.tokens=[value[0] for value in encoded]+[backend.eos_ids[0]]
        assert len(set(self.tokens))==len(self.symbols)
        self.names=dict(zip(self.tokens,self.symbols,strict=True))
        self.token_ids=mx.array(self.tokens)
        self.k=mx.arange(len(self.tokens))
        self.source=self.k<len(names)
        self.constant=(self.k>=len(names))&(self.k<len(names)+len(CONSTANTS))
        self.operator=(self.k>=len(self.tokens)-7)&(self.k<len(self.tokens)-3)
        self.open=self.k==len(self.tokens)-3
        self.close=self.k==len(self.tokens)-2
        self.end=self.k==len(self.tokens)-1
        self.depth=mx.array(0)
        self.operand=mx.array(True)
        self.used_source=mx.array(False)
        self.used_operator=mx.array(False)
        self.position=0

    def __call__(self, scores):
        mx=self.mx
        remaining=CAP-self.position
        needs_operator=mx.where(self.used_operator,0,2)
        source_ok=self.operand&self.source
        constant_ok=self.operand&self.constant&(self.used_source|(remaining>=self.depth+4))
        open_ok=self.operand&self.open&(self.depth<3)&(remaining>=self.depth+4+needs_operator)
        close_ok=(~self.operand)&self.close&(self.depth>0)
        operator_ok=(~self.operand)&self.operator&(remaining>=self.depth+3)
        end_ok=(~self.operand)&self.end&(self.depth==0)&self.used_source&self.used_operator
        allowed=source_ok|constant_ok|open_ok|close_ok|operator_ok|end_ok
        # BatchGenerator can look ahead once after an already selected EOS.
        allowed=mx.where(mx.any(allowed),allowed,self.end)
        compact=mx.take(scores,self.token_ids,axis=-1)
        index=mx.argmax(mx.where(allowed,compact,-mx.inf),axis=-1)
        chosen=index.reshape(())
        is_open=self.open[chosen]
        is_close=self.close[chosen]
        is_operator=self.operator[chosen]
        is_end=self.end[chosen]
        self.depth=self.depth+is_open.astype(mx.int32)-is_close.astype(mx.int32)
        self.operand=mx.where(is_end,self.operand,is_open|is_operator)
        self.used_source=self.used_source|self.source[chosen]
        self.used_operator=self.used_operator|is_operator
        self.position+=1
        return self.token_ids[index]


def proof(question, symbols, quantities):
    if not symbols or symbols[-1]!="END":
        return None,"truncated"
    text=" ".join(symbols[:-1])
    environment={name:(value,{value},0) for name,value in quantities.items()}
    environment.update({name:(value,set(),0) for name,value in CONSTANTS.items()})
    try:
        value,source,operations=evaluate(ast.parse(text,mode="eval").body,text,environment,set())
    except (SyntaxError,ValueError,ZeroDivisionError,OverflowError):
        return None,"cannot_execute"
    if not source or not operations:
        return None,"ungrounded"
    match=[candidate for candidate in options(question) if numeric_value(candidate)==value]
    if len(match)!=1:
        return None,"no_unique_option"
    return dict(formula=text,value=str(value),choice=match[0],operations=operations),"exact_option"


def constrained(backend, requests):
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator, StopSequences

    if not requests:
        return []
    generator=BatchGenerator(backend.model,completion_batch_size=16,prefill_batch_size=len(requests))
    samplers=[ExpressionSampler(backend,names) for _,names in requests]
    try:
        uids=generator.insert([prompt for prompt,_ in requests],max_tokens=[CAP]*len(requests),
            samplers=samplers,stop_sequences=[StopSequences([[s.tokens[-1]]]) for s in samplers])
        outputs={uid:[] for uid in uids}
        finished=set()
        while len(finished)<len(uids):
            replies=generator.next_generated()
            if not replies:
                raise RuntimeError("Structured decoding ended before all active requests")
            for reply in replies:
                outputs[reply.uid].append(reply.token)
                if reply.finish_reason:
                    finished.add(reply.uid)
        mx.synchronize(generator.stream)
        return [(outputs[uid],[sampler.names[t] for t in outputs[uid]]) for uid,sampler in zip(uids,samplers,strict=True)]
    finally:
        generator.close()


def prompts(backend, short_rows, bank, arm):
    from voc_baseline.inference import derived_seed

    calculation="\nWrite one arithmetic expression using the quantity letters and +, -, *, /, or parentheses."
    pairs=[]
    native=[]
    sampling=replace(backend.sampling,temperature=TEMPERATURE)
    for i,(qid,row) in enumerate(zip(short_rows["ids"],short_rows["rows"],strict=True)):
        question=bank[qid].question
        aliases=bindings(question)
        if (row["answer"] or {}).get("finish_reason") in (None,"length") or not aliases:
            continue
        definitions=", ".join(f"{key}={value}" for key,value in (*aliases.items(),*CONSTANTS.items()))
        raw="Problem: "+stem(question)+"\nQuantity letters: "+definitions+"."
        direct=backend.prepare_control(raw+calculation)+backend.encode("Expression:")
        pairs.append((i,question,aliases,direct))
        if arm=="plan_then_formula":
            preview=backend.prepare_control(raw+"\nBriefly describe which of the given quantities to combine. Use the letters.")
            seed=derived_seed(short_rows["seed"],qid,JOB+":plan")
            native.append((preview,PLAN_CAP,seed,False,sampling))
    return pairs,native


def measure(backend, short, fast, bank, arm):
    locations,native=prompts(backend,fast,bank,arm)
    results=[None]*len(fast["ids"])
    plan_by_index={}
    start=perf_counter()
    if native:
        suffix=backend.encode("\n"+"Using the quantity letters, express that calculation. Expression:")
        requests=[]
        for (idx,_,aliases,_),draw,request in zip(locations,backend.generate_many(native),native,strict=True):
            ids=draw.token_ids[:-1] if draw.finish_reason=="eos" else draw.token_ids
            requests.append((request[0]+ids+suffix,aliases))
            plan_by_index[idx]=(draw,len(request[0]))
    else:
        requests=[(direct,aliases) for _,_,aliases,direct in locations]
    for (idx,question,aliases,_),(prompt,_),(tokens,symbols) in zip(locations,requests,constrained(backend,requests),strict=True):
        accepted,reason=proof(question,symbols,aliases)
        draw,plan_input=plan_by_index.get(idx,(None,0))
        result=short.score(bank[fast["ids"][idx]],r"\boxed{"+accepted["choice"]+"}") if accepted else None
        results[idx]=dict(proof=accepted,reason=reason,correct=int(result) if result is not None else None,
                          submitted=len(prompt)+plan_input,generated=len(tokens)+(len(draw.token_ids) if draw else 0),
                          plan=asdict(draw) if draw else None,token_ids=tokens,symbols=symbols)
    return results,perf_counter()-start


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read

    source=root/"mmlupro-477-full-batch-development"
    output=root/"mmlupro-grounded-decode-development"
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest=output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,seal)
        protocol=dict(registration=seal, runner=portable_voc.hash_file(Path(__file__)),
                      parser=portable_voc.hash_file(Path(evaluate.__code__.co_filename)),
                      source=portable_voc.hash_file(source/"AUDIT.json"),model=portable_voc.MODEL_SHA,
                      q=portable_voc.Q_SHA,arms=list(ARMS),cap=CAP,plan_cap=PLAN_CAP,temperature=TEMPERATURE)
        status=dict(registration=protocol,status="running",started=utc(),states=0,target=954,
                    attempts=dict.fromkeys(ARMS,0),proofs=dict.fromkeys(ARMS,0),errors=0)
        if manifest.exists():
            previous=read(manifest)
            assert previous["registration"]==protocol
            status["started"]=previous["started"]
        atomic(manifest,status)
        try:
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            hashes={}
            for index,(name,digest) in enumerate(sorted(read(source/"AUDIT.json")["batch_hashes"].items())):
                path=source/"batches"/name
                assert portable_voc.hash_file(path)==digest
                fast=read(path)
                ids,seed=fast["ids"],fast["seed"]
                save=output/"batches"/name
                if not save.exists():
                    order=ARMS if index%2==0 else ARMS[::-1]
                    branches={arm:measure(backend,v60.short,fast,bank,arm) for arm in order}
                    atomic(save,dict(ids=ids,seed=seed,source=digest,arms=branches,order=order))
                recorded=read(save)
                assert (recorded["ids"],recorded["seed"],recorded["source"])==(ids,seed,digest)
                for arm,(results,_) in recorded["arms"].items():
                    for qid,row,result in zip(ids,fast["rows"],results,strict=True):
                        question=bank[qid].question
                        eligible=(row["answer"] or {}).get("finish_reason") not in (None,"length") and bool(bindings(question))
                        assert (result is not None)==eligible
                        if result is None:
                            continue
                        status["attempts"][arm]+=1
                        accepted,reason=proof(question,result["symbols"],bindings(question))
                        assert (accepted,reason)==(result["proof"],result["reason"])
                        assert result["generated"]==len(result["token_ids"])+(len(result["plan"]["token_ids"]) if result["plan"] else 0)
                        if accepted:
                            status["proofs"][arm]+=1
                            assert result["correct"]==v60.short.score(bank[qid],r"\boxed{"+accepted["choice"]+"}")
                hashes[name]=portable_voc.hash_file(save)
                status.update(states=status["states"]+len(ids),updated=utc())
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","attempts","proofs")}),flush=True)
            assert status["states"]==status["target"]
            atomic(output/"ACQUISITION.json",dict(registration=protocol,batches=hashes,states=status["states"],
                attempts=status["attempts"],proofs=status["proofs"],finished=utc()))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
