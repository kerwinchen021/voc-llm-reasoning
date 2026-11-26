"""Measure how much the frozen Q action tells us about remaining output cost."""

from hashlib import sha256
import json
import re

import numpy as np

from stochastic_voc import checkpoint_cost_forecast as forecasts
from stochastic_voc import mathqa_continuation_development as old
from stochastic_voc import mathqa_program_retrieval_confirm as new
from stochastic_voc import mathqa_query_plan_development as query
from stochastic_voc import roundoff_mathqa_online as source
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_baseline.data import load_problems
from voc_controller.pipeline import settings


ACTIONS=('STOP','CONTINUE','VERIFY','RESTART')
OUTPUT=new.OUTPUT/'PHASE_COST_ANALYSIS.json'


def feature_layout(problem,row):
    q=query.query_features(problem)
    state=row['original_state']
    text=state['text']
    counts=(len(state['reasoning'])/256,np.log1p(text.count('=')),np.log1p(len(re.findall(r'\d+(?:\.\d+)?',text))),
            np.log1p(text.count('\n')),np.log1p(len(re.findall(r'\b(thus|therefore|answer|result)\b',text,re.I))))
    action=[float(row['raw']['action']==name) for name in ACTIONS]
    return (q,[*q,*counts],[*q,*action],[*q,*counts,*action])


def extract(reg,rows):
    cfg,_=settings(reg.with_name('controller.json'))
    questions={p.id:p for p in load_problems(cfg.data)[0]}
    ids=[]
    costs=[]
    regions=[[],[],[],[]]
    for row in rows:
        ids.append(row['problem_id'])
        costs.append(row['output_tokens'])
        for table,entry in zip(regions,feature_layout(questions[ids[-1]],row),strict=True):
            table.append(entry)
    return ids,np.asarray(costs),[np.asarray(region) for region in regions]


def run():
    parent=json.loads(source.REG.read_text())
    train_ids,train_output,train=extract(source.REG,(row for _,row in old.archived(parent)))
    files=sorted((new.OUTPUT/'batches').glob('fallback-*.json'))
    ids,actual,test=extract(new.REG,(row for p in files for row in json.loads(p.read_text())['rows']))
    assert len(set(train_ids))==400 and len(set(ids))==391 and set(train_ids).isdisjoint(ids)
    dev=sorted(set(train_ids),key=lambda q:sha256(('fallback-phase-cost|'+q).encode()).digest())
    v={q:i%5 for i,q in enumerate(dev)}
    fold=np.asarray([v[q] for q in train_ids])
    metrics={}
    for i,features in enumerate(('query_only','query_and_native_prefix','query_and_q_action','query_native_prefix_and_q_action')):
        candidate=[]
        for strength in (16.,48.,192.,768.):
            predicted=np.empty(len(fold))
            for k in range(5):
                a,b=fold!=k,fold==k
                model=forecasts.fit(train[i][a],train_output[a],strength)
                predicted[b]=forecasts.predict(model,train[i][b])
            candidate.append((forecasts.measures(predicted,train_output)['wape'],strength))
        error,strength=min(candidate)
        model=forecasts.fit(train[i],train_output,strength)
        values=forecasts.predict(model,test[i])
        metrics[features]={'penalty':strength,'training_grouped_wape':error,'subsequent_fallback_estimate': forecasts.measures(values,actual)}
    doc=dict(created_utc=utc(),development_questions=400,subsequent_fallback_questions=391,estimates=metrics,
          scope="Retrospective phase-cost comparison. All coefficients and regularization use the older 400 questions. "
                "The study was designed after seeing the aggregate 512-question cost result. Action-conditioned "
                "estimates are available only after the original native prefix and Q decision.",
          source_sha256={str(p):digest(p) for p in (source.REG,new.REG,new.OUTPUT/'AUDIT.json')})
    write(OUTPUT,doc)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    run()
