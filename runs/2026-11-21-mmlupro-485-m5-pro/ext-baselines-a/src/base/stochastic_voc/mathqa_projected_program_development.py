"""Study arithmetic templates that can ignore a locally irrelevant quantity."""

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import sqrt
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_late_actions_full_policy as experiment
from stochastic_voc import mathqa_program_coverage_development as library
from stochastic_voc import mathqa_program_expansion_confirm as original
from stochastic_voc import mathqa_program_retrieval_development as core
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


OUTPUT = Path('outputs/stochastic-mathqa-projected-program-v1-development')
INDEX = re.compile(r'\bn(\d+)\b')
WORD = re.compile(r'[a-z]+')


def contexts(problem):
    spans=list(core.NUMBER.finditer(problem))
    boundaries=[0]+[p.start() for p in spans]+[len(problem)]
    terms=[]
    for i,match in enumerate(spans):
        before=WORD.findall(problem[boundaries[i]:match.start()].casefold())[-3:]
        after=WORD.findall(problem[match.end():boundaries[i+2]].casefold())[:3]
        words=set(before+after)
        if problem[match.end():].lstrip().startswith('%'):
            words.add('percentage')
        terms.append(words)
    return terms


def verified_projections():
    with ZipFile(original.mathqa.SOURCE) as z:
        data=json.loads(z.read('train.json'))
    archive=library.bank(True)
    templates=[]
    extra=[]
    seen=set()
    for i,n,group,form,text in archive:
        positions=sorted({int(m[1]) for m in INDEX.finditer(form)})
        if not positions or n>14:
            continue
        renumber={slot:i for i,slot in enumerate(positions)}
        compiled=INDEX.sub(lambda m:f'n{renumber[int(m[1])]}',form)
        q=data[i]['Problem']
        area=contexts(q)
        assert len(area)==n
        count=len(positions)
        label=data[i]['correct'].strip().lower()
        expected=original.mathqa.numeric_options(data[i]['options'])[label][1]
        operands=core.quantities(q)
        assert library.evaluate(compiled,tuple(operands[p] for p in positions))==expected
        key=(group,compiled)
        if key in seen:
            continue
        seen.add(key)
        templates.append((i,count,group,compiled,text))
        extra.append((n,[area[j] for j in positions]))
    return templates,extra,core.retrieval(templates)


def similarity(left,right):
    if not (left or right):
        return 0.
    return len(left&right)/len(left|right)


def search(query,training,alignment,index):
    question=query.rsplit(' Answer choices are ',1)[0]
    choices={Fraction(v) for v in late.archive.numeric_choices(query).values()}
    values=core.quantities(question)
    n=len(values)
    if not 0<n<=14:
        return None,0.,0.,0.
    masked=original.mathqa.exposure.signature(question)
    q=library.terms(question,True)
    q_role=contexts(question)
    coeff,postings,normalizers=index
    norm=sqrt(sum(coeff.get(t,0.) for t in q))
    neighbors=defaultdict(float)
    for t in sorted(q):
        for length in (n,n-1):
            for i in postings.get((length,t),()):
                neighbors[i]+=coeff[t]
    rankings=sorted(((weight/(norm*normalizers[i]),i) for i,weight in neighbors.items()
                     if training[i][2]!=masked),reverse=True)
    votes=defaultdict(list)
    observed=set()
    for lexical,index_row in rankings[:48]:
        _,length,group,form,_=training[index_row]
        known_arity,role=alignment[index_row]
        if group in observed or (known_arity==n and length==n):
            continue
        observed.add(group)
        distinct=defaultdict(float)
        for picked in combinations(range(n),length):
            structural=sum(similarity(role[k],q_role[j]) for k,j in enumerate(picked))/length
            try:
                value=library.evaluate(form,tuple(values[j] for j in picked))
            except (ValueError,IndexError,AttributeError,TypeError,ZeroDivisionError,OverflowError):
                continue
            if value in choices:
                distinct[value]=max(distinct[value],structural)
        if not distinct:
            continue
        best_role=max(distinct.values())
        leaders=[v for v,quality in distinct.items() if quality==best_role]
        if len(leaders)==1:
            votes[leaders[0]].append((lexical,best_role))
    if not votes:
        return None,0.,0.,0.
    weight={key:sum(lex*lex*(.5+role) for lex,role in fragments) for key,fragments in votes.items()}
    winner=max(weight,key=weight.get)
    lex=max(l for l,_ in votes[winner])
    role=max(r for _,r in votes[winner])
    return winner,lex,weight[winner]/sum(weight.values()),role


def development_panel(name,templates):
    cohort,seeds,records=experiment.history(name)
    data=read_jsonl(cohort)
    decisions=original.route(data)['decisions']
    archive={(r['problem_id'],r['seed']):r for r in records}
    paired={}
    for path in sorted(late.DEV.glob(f'{name}-*.json')):
        for row in json.loads(path.read_text())['records']:
            paired[row['id'],row['seed']]=row
    truth=np.asarray([Fraction(r['answer']) for r in data],dtype=object)
    baseline=np.asarray([[[archive[r['id'],s][k] for k in ('correct','output_tokens')]
                          for s in seeds] for r in data],dtype=int)
    established=baseline.copy()
    new=[]
    for i,item in enumerate(data):
        key=item['id']
        kind,value=decisions[key]
        if kind!='fallback':
            established[i]=[int(Fraction(value)==truth[i]),0]
            new.append((None,0.,0.,0.))
            continue
        for k,seed in enumerate(seeds):
            r=paired.get((key,seed))
            if r:
                entry=r['arms']['verify']
                established[i,k]=[int(entry['correct']),r['tokens_already_spent']+entry['tokens']]
        new.append(search(item['question'],*templates))
    return data,truth,baseline,established,np.asarray(new,dtype=object)


def score(policy,baseline):
    accuracy=(policy[:,:,0]-baseline[:,:,0]).mean(axis=0)
    return dict(seed_deltas=accuracy.tolist(),accuracy_delta=float(accuracy.mean()),
                token_saving=float(1-policy[:,:,1].sum()/baseline[:,:,1].sum()))


def run():
    started=perf_counter()
    templates=verified_projections()
    panels=[development_panel(name,templates) for name in ('old400','old512')]
    ids=np.asarray([item['id'] for panel in panels for item in panel[0]])
    folds=np.asarray([int.from_bytes(sha256(('mathqa-projection|'+q).encode()).digest()[:4],'big')%5 for q in ids])
    truth,baseline,base,drafts=[np.concatenate([panel[i] for panel in panels]) for i in range(1,5)]
    groups=[slice(0,400),slice(400,912)]
    group=np.r_[np.zeros(400,dtype=int),np.ones(512,dtype=int)]
    assert len(ids)==912
    proposals={}
    value,lexical,consensus,role=drafts.T
    correctly=(value==truth)
    for l,c,k in product((.15,.20,.30,.40),(.55,.65,.75,.85,.95),(.0,.10,.20)):
        picked=(value!=None)&(lexical>=l)&(consensus>=c)&(role>=k)
        changed=base.copy()
        changed[picked,:,0]=correctly[picked,None]
        changed[picked,:,1]=0
        proposals[l,c,k]=(picked,changed)
    held=base.copy()
    selected=[]
    for fold in range(5):
        train=folds!=fold
        plausible=[]
        for rule,(_,policy) in proposals.items():
            train_windows=[train&(group==i) for i in (0,1)]
            results=[score(policy[w],baseline[w]) for w in train_windows]
            if all(min(r['seed_deltas'])>=.001 for r in results):
                plausible.append((min(d['token_saving'] for d in results),rule))
        if plausible:
            _,rule=max(plausible)
            held[~train]=proposals[rule][1][~train]
            selected.append(rule)
        else:
            selected.append(None)
    fitted=[]
    for rule,(mask,policy) in proposals.items():
        summary=[score(policy[j],baseline[j]) for j in groups]
        if all(min(item["seed_deltas"])>=.001 for item in summary):
            fitted.append((min(item["token_saving"] for item in summary),rule,summary,int(mask.sum())))
    winner=max(fitted,key=lambda x:x[:2]) if fitted else None
    result=dict(created_utc=utc(),policy_scope='Arithmetic projections evaluated only on earlier measured question groups.',
        verified_train_templates=len(templates[0]),fit_questions=len(ids),folds=5,thresholds=selected,
        recorded_late_policy=[score(base[j],baseline[j]) for j in groups],
        added_arithmetic_quality=[score(held[j],baseline[j]) for j in groups],
        chosen_full_development_rule=winner[1] if winner else None,
        full_development_endpoints=winner[2] if winner else None,
        full_development_new_program_questions=winner[3] if winner else 0,
        measured_development_seconds=perf_counter()-started,
        inputs={str(p):digest(p) for p in (experiment.REG,late.REG,late.DEV/'AUDIT.json',original.REG,Path(__file__))})
    OUTPUT.mkdir(exist_ok=True)
    write(OUTPUT/'AUDIT.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
