"""Screen exact arithmetic operations and retrieval coverage on MathQA development."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, factorial, gcd, isqrt, lcm, sqrt
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from stochastic_voc import mathqa_continuation_development as measured
from stochastic_voc import mathqa_program_retrieval_development as core
from stochastic_voc import prepare_roundoff_mathqa as mathqa
from stochastic_voc import roundoff_mathqa_online as archive
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


ROOT=Path("outputs/stochastic-mathqa-program-coverage-v1-development")
STEP=re.compile(r"([a-z_]+)\(([^()]*)\)")
AREA={"rectangle_area":lambda a,b:a*b,"triangle_area":lambda a,b:a*b/2,
      "rectangle_perimeter":lambda a,b:2*(a+b),"square_area":lambda a:a*a,
      "square_perimeter":lambda a:4*a,"volume_cube":lambda a:a*a*a,
      "volume_rectangular_prism":lambda a,b,c:a*b*c}


def rational_sqrt(x):
    a,b=isqrt(x.numerator),isqrt(x.denominator)
    if a*a!=x.numerator or b*b!=x.denominator:
        raise ValueError("Root is outside the rational domain")
    return Fraction(a,b)


def integer_operation(function,values,limit=10000):
    if any(v.denominator!=1 or abs(v)>limit for v in values):
        raise ValueError("Integer arguments required")
    return Fraction(function(*(int(v) for v in values)))


def operation(name,args):
    if name in core.FUNCTIONS:
        return core.FUNCTIONS[name](*args)
    if name in AREA:
        return AREA[name](*args)
    if name=='power' and len(args)==2 and args[1].denominator==1 and abs(args[1])<=6:
        return args[0]**int(args[1])
    if name=='inverse' and len(args)==1:
        return 1/args[0]
    if name=='negate' and len(args)==1:
        return -args[0]
    if name=='sqrt' and len(args)==1:
        return rational_sqrt(args[0])
    if name=='floor' and len(args)==1:
        return Fraction(args[0]//1)
    if name in ('min','max') and len(args)==2:
        return min(args) if name=='min' else max(args)
    if name=='factorial' and len(args)==1:
        return integer_operation(factorial,args,26)
    if name=='choose' and len(args)==2:
        return integer_operation(comb,args,100)
    if name in ('gcd','lcm') and len(args)==2:
        return integer_operation(gcd if name=='gcd' else lcm,args)
    if name=='reminder' and len(args)==2:
        return integer_operation(lambda a,b:a%b,args)
    raise ValueError("Unsupported exact operation")


def evaluate(code,values):
    outputs=[]
    for part in code.strip('| ').split('|'):
        name,args=STEP.fullmatch(part.strip()).groups()
        decoded=[]
        for arg in args.split(','):
            item=arg.strip()
            if item.startswith('n') and item[1:].isdigit():
                decoded.append(values[int(item[1:])])
            elif item.startswith('#') and item[1:].isdigit():
                decoded.append(outputs[int(item[1:])])
            elif item.startswith('const_'):
                decoded.append(Fraction(item[6:].replace('_','.')))
            else:
                raise ValueError("Unsupported reference")
        v=operation(name,decoded)
        if max(abs(v.numerator),v.denominator)>10**24:
            raise ValueError("Arithmetic overflow")
        outputs.append(v)
    return outputs[-1]


def terms(body, tail):
    main=core.terms(body)
    if tail:
        last=[t.strip() for t in re.split(r"(?<!\d)[.!?]\s+",body) if t.strip()][-1]
        main.update('target '+t for t in core.terms(last))
    return main


def bank(tail):
    with ZipFile(mathqa.SOURCE) as handle:
        training=json.loads(handle.read('train.json'))
    rows=[]
    used=set()
    for idx,r in enumerate(training):
        variants=mathqa.numeric_options(r['options'])
        answer=r['correct'].strip().lower()
        if not variants or answer not in variants:
            continue
        q=r['Problem']; values=core.quantities(q); form=r['linear_formula']
        try:
            if evaluate(form,values)!=variants[answer][1]:
                continue
        except (AttributeError,TypeError,ValueError,IndexError,ZeroDivisionError,OverflowError):
            continue
        signature=mathqa.exposure.signature(q)
        if (signature,form) in used:
            continue
        used.add((signature,form))
        rows.append((idx,len(values),signature,form,terms(q,tail)))
    return rows


def ranked_results(question, library, index, tail):
    q, _=question.rsplit(' Answer choices are ',1)
    y={Fraction(t) for t in measured.numeric_choices(question).values()}
    values=core.quantities(q)
    masked=mathqa.exposure.signature(q)
    weights,postings,normalizers=index
    query=terms(q,tail)
    length=sqrt(sum(weights.get(t,0.) for t in query))
    sums=defaultdict(float)
    for term in sorted(query):
        for i in postings.get((len(values),term),()):
            sums[i]+=weights[term]
    ordered=sorted(((v/(length*normalizers[i]),i) for i,v in sums.items() if library[i][2]!=masked),reverse=True)
    answer_votes=defaultdict(list)
    used=set()
    results={}
    for j,(similarity,i) in enumerate(ordered[:64],1):
        _,_,group,form,_=library[i]
        if group not in used:
            used.add(group)
            try:
                output=evaluate(form,values)
            except (AttributeError,TypeError,ValueError,IndexError,ZeroDivisionError,OverflowError):
                output=None
            if output in y:
                answer_votes[output].append(similarity)
        if j in (12,32,64) or j==len(ordered):
            weight={val:sum(s*s for s in votes) for val,votes in answer_votes.items()}
            best=max(weight,key=weight.get) if weight else None
            record=(best,max(answer_votes[best]),weight[best]/sum(weight.values()),len(answer_votes[best])) if weight else (None,0.,0.,0)
            results[j]=record
    default=results[max(results)] if results else (None,0.,0.,0)
    return [results.get(k,default) for k in (12,32,64)]


def run():
    start=perf_counter()
    assert digest(mathqa.SOURCE)==mathqa.SOURCE_SHA
    plan=json.loads(archive.REG.read_text())
    data={r['id']:r for r in read_jsonl(mathqa.COHORT)}
    raw=defaultdict(dict)
    for _,r in measured.archived(plan):
        raw[r['problem_id']][r['seed']]=r
    keys=sorted(data,key=lambda q:sha256(('expanded-program|'+q).encode()).digest())
    fold=np.arange(len(keys))%5
    hits=np.asarray([[raw[q][s]['correct'] for s in archive.SEEDS] for q in keys],dtype=int)
    tokens=np.asarray([[raw[q][s]['output_tokens'] for s in archive.SEEDS] for q in keys])
    candidates={}
    training_counts=[]
    for tail in (False,True):
        library=bank(tail)
        training_counts.append(len(library))
        index=core.retrieval(library)
        alternatives=[ranked_results(data[q]['question'],library,index,tail) for q in keys]
        for j,k in enumerate((12,32,64)):
            value=[row[j] for row in alternatives]
            correct=np.asarray([item[0]==Fraction(data[q]['answer']) for q,item in zip(keys,value,strict=True)],dtype=int)
            for similarity,majority,min_votes in product((.20,.30,.45,.55,.65),(.55,.65,.75,.85,.95),(1,2)):
                mask=np.asarray([v is not None and s>=similarity and m>=majority and n>=min_votes for v,s,m,n in value])
                candidates[(tail,k,similarity,majority,min_votes)]=(mask,correct)
    chosen=np.zeros(len(keys),dtype=bool)
    next_hits=np.zeros(len(keys),dtype=int)
    configurations=[]
    for i in range(5):
        train,held=fold!=i,fold==i
        scores=[]
        for params,(mask,correct) in candidates.items():
            active=mask&train
            gain=(correct[active,None]-hits[active]).sum(axis=0)
            if min(gain)>0:
                scores.append((int(tokens[active].sum()),params))
        if not scores:
            configurations.append(None)
            continue
        _,selected=max(scores)
        mask,correct=candidates[selected]
        chosen[held]=mask[held]
        next_hits[held]=correct[held]
        configurations.append(selected)
    gain=(next_hits[chosen,None]-hits[chosen]).sum(axis=0)
    ROOT.mkdir(exist_ok=False)
    result=dict(created_utc=utc(),training_programs=training_counts,development_questions=len(keys),folds=5,
         accepted_questions=int(chosen.sum()),accuracy_delta=float(gain.sum()/800),per_seed_gains=gain.tolist(),
         saving=float(tokens[chosen].sum()/tokens.sum()),selected= configurations,execution_and_index_seconds=perf_counter()-start,
         role="Development. Fit arithmetic and target-word retrieval on the published train release. Select threshold "
              "and retrieval width within four folds; report observed paired effect on the fifth.",
         source_registration_sha256=digest(archive.REG))
    write(ROOT/'AUDIT.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
