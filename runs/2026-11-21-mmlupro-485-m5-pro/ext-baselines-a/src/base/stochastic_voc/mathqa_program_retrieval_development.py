"""Evaluate a bounded arithmetic program action learned from the MathQA train split."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import log, sqrt
import json
import operator
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from stochastic_voc import mathqa_continuation_development as observed
from stochastic_voc import prepare_roundoff_mathqa as source
from stochastic_voc import roundoff_mathqa_online as archive
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


ROOT=Path("outputs/stochastic-mathqa-program-retrieval-v1-development")
NUMBER=re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?![\w.])")
OPERATION=re.compile(r"(add|subtract|multiply|divide|power|inverse|negate)\(([^()]*)\)")
FUNCTIONS={"add":operator.add,"subtract":operator.sub,"multiply":operator.mul,"divide":operator.truediv}


def quantities(text):
    return tuple(Fraction(match.group().replace(",","")) for match in NUMBER.finditer(text))


def terms(text):
    words=re.findall(r"[a-z]+|#",NUMBER.sub(" # ",text.casefold()))
    return set(words)|{" ".join(words[i:i+n]) for n in (2,3) for i in range(len(words)-n+1)}


def execute(code, numbers):
    result=[]
    for instruction in code.strip('| ').split('|'):
        parsed=OPERATION.fullmatch(instruction.strip())
        if not parsed:
            raise ValueError("Unsupported arithmetic instruction")
        name,args=parsed.groups()
        values=[]
        for item in args.split(','):
            token=item.strip()
            if token.startswith('n') and token[1:].isdigit():
                values.append(numbers[int(token[1:])])
            elif token.startswith('#') and token[1:].isdigit():
                values.append(result[int(token[1:])])
            elif token.startswith('const_'):
                values.append(Fraction(token[6:].replace('_','.')))
            else:
                raise ValueError("Unsupported numeric reference")
        if name in FUNCTIONS and len(values)==2:
            value=FUNCTIONS[name](*values)
        elif name=='power' and len(values)==2 and values[1].denominator==1 and abs(values[1])<=6:
            value=values[0]**int(values[1])
        elif name=='inverse' and len(values)==1:
            value=1/values[0]
        elif name=='negate' and len(values)==1:
            value=-values[0]
        else:
            raise ValueError("Unsupported argument list")
        if not isinstance(value,Fraction) or max(abs(value.numerator),value.denominator)>10**24:
            raise ValueError("Program exceeds the arithmetic bound")
        result.append(value)
    return result[-1]


def verified_bank():
    assert digest(source.SOURCE)==source.SOURCE_SHA
    with ZipFile(source.SOURCE) as release:
        training=json.loads(release.read('train.json'))
    result=[]
    template_ids=set()
    for idx,row in enumerate(training):
        q=row['Problem']
        options=source.numeric_options(row['options'])
        label=row['correct'].strip().lower()
        if not options or label not in options:
            continue
        numbers=quantities(q)
        code=row['linear_formula']
        try:
            if execute(code,numbers)!=options[label][1]:
                continue
        except (ValueError,IndexError,ZeroDivisionError,OverflowError):
            continue
        body=source.exposure.signature(q)
        if (body,code) in template_ids:
            continue
        template_ids.add((body,code))
        result.append((idx,len(numbers),body,code,terms(q)))
    return result


def retrieval(bank):
    counter=Counter(term for *_,doc in bank for term in doc)
    weights={term:log(1+len(bank)/freq)**2 for term,freq in counter.items()}
    postings=defaultdict(list)
    norm=[]
    for i,(_,n,_,_,doc) in enumerate(bank):
        norm.append(sqrt(sum(weights[t] for t in doc)))
        for t in doc:
            postings[n,t].append(i)
    return weights,postings,norm


def propose(question,bank,index):
    body, text=question.rsplit(' Answer choices are ',1)
    options={Fraction(x) for x in text.removesuffix('. Give the numerical value.').split(', ')}
    numbers=quantities(body)
    masked=source.exposure.signature(body)
    weights,postings,norm=index
    active=terms(body)
    length=sqrt(sum(weights.get(t,0.) for t in active))
    similarity=defaultdict(float)
    for t in sorted(active):
        for i in postings.get((len(numbers),t),()):
            similarity[i]+=weights[t]
    ranked=sorted(((v/(length*norm[i]),i) for i,v in similarity.items() if bank[i][2]!=masked),reverse=True)
    votes=defaultdict(list)
    used=set()
    for resemblance,i in ranked[:12]:
        _,_,group,code,_=bank[i]
        if group in used:
            continue
        used.add(group)
        try:
            answer=execute(code,numbers)
        except (ValueError,IndexError,ZeroDivisionError,OverflowError):
            continue
        if answer in options:
            votes[answer].append(resemblance)
    if not votes:
        return None,0.,0.,0
    weight={key:sum(x*x for x in choice) for key,choice in votes.items()}
    answer=max(weight,key=weight.get)
    return answer,max(votes[answer]),weight[answer]/sum(weight.values()),len(votes[answer])


def run():
    start=perf_counter()
    training=verified_bank()
    assert training
    candidates={row['id']:row for row in read_jsonl(archive.data.COHORT)}
    index=retrieval(training)
    setup_seconds=perf_counter()-start
    controls=defaultdict(list)
    for _,r in observed.archived(json.loads(archive.REG.read_text())):
        controls[r['problem_id']].append((r['correct'],r['output_tokens']))
    assert len(controls)==len(candidates)==400 and all(len(p)==2 for p in controls.values())
    results={}
    start=perf_counter()
    for key,q in candidates.items():
        answer,similarity,consensus,agreement=propose(q['question'],training,index)
        results[key]=dict(answer=str(answer) if answer is not None else None,similarity=similarity,
                          consensus=consensus,agreement=agreement,correct=answer==Fraction(q['answer']))
    inference_seconds=perf_counter()-start
    policies={}
    for cut in (.35,.45,.55,.65,.75,.85):
        accepted={q for q,r in results.items() if r['similarity']>=cut and r['consensus']>=.75 and r['agreement']>=2}
        original_hits=sum(hit for rows in controls.values() for hit,_ in rows)
        original_tokens=sum(tokens for rows in controls.values() for _,tokens in rows)
        swapped=sum(int(results[q]['correct'])-int(hit) for q in accepted for hit,_ in controls[q])
        saved=sum(tokens for q in accepted for _,tokens in controls[q])
        policies[str(cut)]=dict(accepted_questions=len(accepted),symbolic_accuracy=(sum(results[q]['correct'] for q in accepted)/len(accepted) if accepted else None),
              resulting_accuracy=(original_hits+swapped)/800,accuracy_delta=swapped/800,token_saving=saved/original_tokens)
    ROOT.mkdir(exist_ok=False)
    out=dict(created_utc=utc(),verified_train_programs=len(training),questions=400,states=800,policies=policies,
         index_setup_seconds=setup_seconds,search_seconds_per_query=inference_seconds/400,
         role="Development evaluation. Only author training formulas enter retrieval. The same number-masked question "
              "cannot be a neighbor. The original generation remains the fallback. The arithmetic action emits zero "
              "model tokens. End-to-end deployment latency needs a separate measurement.",
         archive_sha256=source.SOURCE_SHA,registration_sha256=digest(archive.REG))
    write(ROOT/'AUDIT.json',out)
    write(ROOT/'PREDICTIONS.json',results)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    run()
