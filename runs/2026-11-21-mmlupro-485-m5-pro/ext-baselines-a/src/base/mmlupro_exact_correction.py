"""Measure two independent, bounded rational-calculation correction actions."""

import ast
from dataclasses import asdict, replace
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from mmlupro_route_confirmation import REG, options
import portable_voc
from voc_baseline.grading import numeric_value
from voc_controller.state import OPS, normalize_math


CAP=96
TEMPERATURE=.15
JOB="mmlupro-exact-correction-v1"
PROMPTS={
    "decompose": "Break the requested amount into named intermediate quantities. Compute each once.",
    "normalize": "Write the relation for the requested quantity first in your mind. Express ratios and percentages before combining quantities.",
}
RULES=(
    "\nOutput only assignments of the form x = expression, in dependency order. "
    "Use lowercase short names, numbers from the problem, parentheses and + - * /. "
    "You may use 0, 1, 2 and 100 for arithmetic conventions. "
    "End with answer = expression and then stop. Do not include prose or code fences.\n\n"
)
EXAMPLES={
    "decompose": (
        "Problem: A unit costs 32 dollars. Buy 15 units, then deduct a 10 percent discount. What do you pay?\n"
        "Calculation:\ncost = 32 * 15\ndiscount = cost * 10 / 100\nanswer = cost - discount\n\n"
    ),
    "normalize": (
        "Problem: A 42-mile trip takes 3 hours. At that rate, how far can you go in 8 hours?\n"
        "Calculation:\nrate = 42 / 3\nanswer = rate * 8\n\n"
    ),
}
ASSIGN=re.compile(r"([a-z]{1,12})\s*=\s*([a-z0-9.()+*/ \t-]{1,100})")
NUM=re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![\w.])")
WORDS={name:Fraction(i) for i,name in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
WORDS.update(half=Fraction(1,2),quarter=Fraction(1,4),dozen=Fraction(12))
STRUCTURAL={Fraction(i) for i in (0,1,2,100)}


def stem(question):
    return question.rsplit(" Answer choices are ",1)[0]


def roots(question):
    normalized=normalize_math(stem(question).casefold())
    numbers={Fraction(text) for text in NUM.findall(normalized) if len(text)<=30}
    numbers.update(WORDS[word] for word in re.findall(r"[a-z]+",normalized) if word in WORDS)
    return numbers


def evaluate(tree, source, variables, allowed):
    if isinstance(tree,ast.Constant) and type(tree.value) in (int,float):
        value=Fraction(ast.get_source_segment(source,tree))
        if value not in allowed and -value not in allowed:
            raise ValueError("Unstated operand")
        return value,{value},0
    if isinstance(tree,ast.Name) and tree.id in variables:
        return variables[tree.id]
    if isinstance(tree,ast.UnaryOp) and type(tree.op) in (ast.UAdd,ast.USub):
        value,used,ops=evaluate(tree.operand,source,variables,allowed)
        return (-value if isinstance(tree.op,ast.USub) else value),used,ops
    if not isinstance(tree,ast.BinOp) or type(tree.op) not in OPS:
        raise ValueError("Unsupported expression")
    lhs,first,lops=evaluate(tree.left,source,variables,allowed)
    rhs,second,rops=evaluate(tree.right,source,variables,allowed)
    value=OPS[type(tree.op)](lhs,rhs)
    if abs(value.numerator)>10**24 or value.denominator>10**24:
        raise ValueError("Oversize rational")
    return value,first|second,1+lops+rops


def verify(question, text, finish):
    mentioned=roots(question)
    offered=options(question)
    variables={}
    # A line cut at the token limit is incomplete even if it could be parsed.
    if finish=="length" and not text.endswith("\n"):
        text=text.rsplit("\n",1)[0] if "\n" in text else ""
    for raw in text.strip().splitlines()[:8]:
        row=raw.strip()
        if row.lower() in ("calculation:","```", "```text") or not row:
            continue
        match=ASSIGN.fullmatch(normalize_math(row.casefold()))
        if not match:
            return None,"invalid_line"
        name,expression=match.groups()
        if name in variables:
            return None,"duplicate_name"
        try:
            expression=expression.strip()
            node=ast.parse(expression,mode="eval")
            if sum(1 for _ in ast.walk(node))>48:
                return None,"expression_size"
            value,used,operations=evaluate(node.body,expression,variables,mentioned|STRUCTURAL)
        except (SyntaxError,ValueError,ZeroDivisionError,OverflowError):
            return None,"cannot_execute"
        if name!="answer":
            variables[name]=(value,used,operations)
            continue
        if not operations or not (used|{-n for n in used}) & mentioned:
            return None,"ungrounded_result"
        matches=[choice for choice in offered if numeric_value(choice)==value]
        if len(matches)!=1:
            return None,"no_unique_option"
        return dict(choice=matches[0],value=str(value),operations=operations,
                    intermediate_steps=len(variables),literals=sorted(map(str,used))),"exact_option"
    return None,"no_completed_answer"


def measure(backend, short, bank, ids, rows, arm, seed):
    from voc_baseline.inference import derived_seed

    sampling=replace(backend.sampling,temperature=TEMPERATURE)
    prompts,slots=[],[]
    for i,(qid,row) in enumerate(zip(ids,rows,strict=True)):
        problem=bank[qid]
        if (row["answer"] or {}).get("finish_reason") in (None,"length") or not roots(problem.question):
            continue
        prompt=backend.prepare_control(PROMPTS[arm]+RULES+EXAMPLES[arm]+"Problem: "+stem(problem.question))
        prompt+=backend.encode("Calculation:\n")
        prompts.append((prompt,CAP,derived_seed(seed,qid,JOB+":"+arm),False,sampling))
        slots.append((i,problem))
    begin=perf_counter()
    draws=backend.generate_many(prompts)
    results=[None]*len(ids)
    for (i,problem),request,draw in zip(slots,prompts,draws,strict=True):
        proof,reason=verify(problem.question,draw.text,draw.finish_reason)
        results[i]=dict(generated=len(draw.token_ids),submitted=len(request[0]),reason=reason,
            proof=proof,draw=asdict(draw),correct=(int(short.score(problem,r"\boxed{"+proof["choice"]+"}")) if proof else None))
    return results,perf_counter()-begin


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read

    source=root/"mmlupro-477-full-batch-development"
    reference=root/"mmlupro-477-route-confirmation"
    resume=root/"mmlupro-draft-actions-development"
    output=root/"mmlupro-exact-correction-development"
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest=output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registration=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,registration)
        protocol=dict(registration=registration,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
            runner=portable_voc.hash_file(Path(__file__)),cap=CAP,temperature=TEMPERATURE,arms=list(PROMPTS),
            inputs={p.name:portable_voc.hash_file(p/"AUDIT.json") for p in (source,reference,resume)})
        started=utc()
        if manifest.exists():
            prev=read(manifest)
            assert prev["registration"]==protocol
            started=prev["started"]
        status=dict(registration=protocol,status="running",started=started,states=0,target=954,
                    attempts=dict.fromkeys(PROMPTS,0),proofs=dict.fromkeys(PROMPTS,0),errors=0)
        atomic(manifest,status)
        try:
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            hashes={}
            for n,(name,digest) in enumerate(sorted(read(source/"AUDIT.json")["batch_hashes"].items())):
                path=source/"batches"/name
                assert portable_voc.hash_file(path)==digest
                data=read(path)
                ids,seed,rows=(data[k] for k in ("ids","seed","rows"))
                assert all((qid,seed)==(row["id"],row["seed"]) for qid,row in zip(ids,rows,strict=True))
                saved=output/"batches"/name
                if not saved.exists():
                    order=list(PROMPTS) if n%2==0 else list(reversed(PROMPTS))
                    arms={arm:measure(backend,v60.short,bank,ids,rows,arm,seed) for arm in order}
                    atomic(saved,dict(ids=ids,seed=seed,source=digest,arms=arms,order=order))
                recorded=read(saved)
                assert (ids,seed,digest)==(recorded["ids"],recorded["seed"],recorded["source"])
                for arm,(attempts,_) in recorded["arms"].items():
                    for qid,row,trial in zip(ids,rows,attempts,strict=True):
                        expected=(row["answer"] or {}).get("finish_reason") not in (None,"length") and bool(roots(bank[qid].question))
                        assert (trial is not None)==expected
                        if trial is None:
                            continue
                        status["attempts"][arm]+=1
                        assert trial["generated"]==len(trial["draw"]["token_ids"]) and 0<trial["generated"]<=CAP
                        proof,reason=verify(bank[qid].question,trial["draw"]["text"],trial["draw"]["finish_reason"])
                        assert (proof,reason)==(trial["proof"],trial["reason"])
                        if proof:
                            status["proofs"][arm]+=1
                            assert trial["correct"]==v60.short.score(bank[qid],r"\boxed{"+proof["choice"]+"}")
                hashes[name]=portable_voc.hash_file(saved)
                status.update(states=status["states"]+len(ids),updated=utc())
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","attempts","proofs")}),flush=True)
            assert status["states"]==status["target"]
            atomic(output/"ACQUISITION.json",dict(registration=protocol,batches=hashes,
                   states=status["states"],attempts=status["attempts"],proofs=status["proofs"],finished=utc()))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
