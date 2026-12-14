"""Screen an additional exact arithmetic route that can omit two displayed numbers."""

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import sqrt
from pathlib import Path

import numpy as np

from stochastic_voc import mathqa_earlier_cap_development as measured
from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_program_retrieval_development as original
from stochastic_voc import mathqa_projected_program_development as projected
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


OUTPUT=Path('outputs/stochastic-mathqa-two-quantity-projection-v1-development')


def propose(query,all_templates,alignment,index):
    q=query.rsplit(' Answer choices are ',1)[0]
    visible=original.quantities(q)
    n=len(visible)
    if not 3<=n<=14:
        return None,0.,0.,0.
    choices={Fraction(x) for x in late.archive.numeric_choices(query).values()}
    masked=original.source.exposure.signature(q)
    features=projected.library.terms(q,True)
    role_context=projected.contexts(q)
    idf,postings,normalizers=index
    normal=sqrt(sum(idf.get(term,0.) for term in features))
    matches=defaultdict(float)
    for term in sorted(features):
        for i in postings.get((n-2,term),()):
            matches[i]+=idf[term]
    ranked=sorted(((w/(normal*normalizers[i]),i) for i,w in matches.items()
                   if all_templates[i][2]!=masked),reverse=True)[:32]
    roles=[(i,v) for i,v in enumerate(combinations(range(n),n-2))]
    votes=defaultdict(list)
    used=set()
    for lexical,i in ranked:
        _,m,group,formula,_=all_templates[i]
        if group in used:
            continue
        used.add(group)
        _,training=alignment[i]
        context=np.asarray([[projected.similarity(a,b) for b in role_context] for a in training])
        score=np.asarray([sum(context[k,j] for k,j in enumerate(t))/m for _,t in roles])
        highest=float(score.max())
        # Only examine alignments with the best visible operand context.
        if highest==0:
            continue
        supported={}
        for (_,pick),good in zip(roles,score,strict=True):
            if good<highest-1.e-12:
                continue
            try:
                value=projected.library.evaluate(formula,tuple(visible[j] for j in pick))
            except (ValueError,IndexError,AttributeError,TypeError,ZeroDivisionError,OverflowError):
                continue
            supported[value]=good
        if len(supported)==1:
            value,alignment_score=next(iter(supported.items()))
            if value in choices:
                votes[value].append((lexical,alignment_score))
    if not votes:
        return None,0.,0.,0.
    totals={key:sum(s*s*(.5+x) for s,x in evidence) for key,evidence in votes.items()}
    guess=max(totals,key=totals.get)
    return guess,max(w for w,_ in votes[guess]),totals[guess]/sum(totals.values()),max(r for _,r in votes[guess])


def run():
    raw=json.loads((measured.OUTPUT/'AUDIT.json').read_text())
    selected=tuple(raw['selected'])
    i=measured.FULL_MENU.index(selected)
    data=[]
    templates=projected.verified_projections()
    decisions=json.loads((measured.ROOT/'DECISIONS.json').read_text())
    for label in measured.PANELS:
        ids,truth,alternatives=measured.panel(label)
        file,_,_=measured.development.history(label)
        bank={r['id']:r for r in read_jsonl(file)}
        projected_here=[]
        for q in ids:
            record=bank[q]
            row=None,0.,0.,0.
            if decisions[label][q][0]=='fallback':
                row=propose(record['question'],*templates)
            projected_here.append((row[0] == Fraction(record['answer']),row[0] is not None,*row[1:]))
        data.append((label,ids,truth,alternatives[:,:,i],np.asarray(projected_here)))
    policies={}
    for parameters in product((.15,.20,.30,.40),(.60,.75,.90,1.),(.10,.20,.30)):
        each=[]
        for _,_,_,stable,measures in data:
            mask=(measures[:,1]>0)&np.all(measures[:,2:]>=np.asarray(parameters),axis=1)
            chosen=stable.copy()
            chosen[mask,:,0]=measures[mask,0,None]
            chosen[mask,:,1]=0
            each.append((chosen,mask))
        policies[parameters]=each

    folds=[np.asarray([int.from_bytes(sha256(('two-quantity|'+q).encode()).digest()[:4],'big')%5
                       for q in keys]) for _,keys,_,_,_ in data]
    def select(masks):
        ranked=[]
        for recipe,each in policies.items():
            scores=[projected.score(predictions[active], panel[2][active])
                    for (predictions,_),panel,active in zip(each,data,masks,strict=True)]
            if all(min(score['seed_deltas'])>=.001 for score in scores):
                ranked.append((min(s['token_saving'] for s in scores),recipe,scores))
        return max(ranked,key=lambda x:x[:2]) if ranked else None

    held=[row[3].copy() for row in data]
    chosen=[]
    reached=[0,0]
    for fold in range(5):
        train=[g!=fold for g in folds]
        selection=select(train)
        chosen.append(selection[1] if selection else None)
        if selection:
            recipe=selection[1]
            for j,((pred,admitted),train_group) in enumerate(zip(policies[recipe],train,strict=True)):
                held[j][~train_group]=pred[~train_group]
                reached[j]+=int(np.sum(admitted&~train_group))
    final=select([np.ones(len(q),dtype=bool) for q in folds])
    doc=dict(created_utc=utc(),new_questions_used=False,prior_policy=list(selected),source_questions=sum(len(x[1]) for x in data),
        cross_validation_rules=chosen,source_added_program_queries=reached,fully_fitted_rule=final[1] if final else None,
        holdout_by_panel={row[0]:dict(previous=projected.score(row[3],row[2]),
            candidate=projected.score(predictions,row[2])) for row,predictions in zip(data,held,strict=True)},
        fully_fitted_results=final[2] if final else None,source_sha256={str(p):digest(p) for p in
            (measured.REG,measured.OUTPUT/'AUDIT.json',Path(__file__),Path(projected.__file__))})
    OUTPUT.mkdir(exist_ok=True)
    write(OUTPUT/'AUDIT.json',doc)
    print(json.dumps(doc,indent=2))


if __name__=='__main__':
    run()
