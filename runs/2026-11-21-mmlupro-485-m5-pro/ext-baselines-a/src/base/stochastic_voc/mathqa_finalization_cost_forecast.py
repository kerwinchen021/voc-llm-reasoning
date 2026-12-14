"""Forecast paid remaining output once MathQA finalization actually starts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from stochastic_voc import checkpoint_cost_forecast as ridge
from stochastic_voc import mathqa_earlier_cap_development as source
from stochastic_voc import mathqa_validation_cost_forecast as base
from stochastic_voc import mathqa_validation_replication as study
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs


TOKENIZER = Path('work/p12-qwen-fp16/tokenizer.json')
LOCK = study.ROOT/'FINALIZATION_COST_ADDENDUM.json'
OUT = study.OUTPUT/'FINALIZATION_COST_AUDIT.json'
ANSWER_TOKENS = 128
REGULARIZATION = 48.
ACTIVE = re.compile(r'\b(thus|therefore|hence|answer|result)\b',re.I)
NUMERIC = re.compile(r'\d+(?:\.\d+)?')
STAGE = 'native_state_with_chosen_q_action'


def counts(text):
    return [np.log1p(text.count('=')), np.log1p(text.count('\n')), np.log1p(text.count('\\boxed')),
            np.log1p(len(ACTIVE.findall(text))), np.log1p(len(set(NUMERIC.findall(text))))]


def make_table(reg, rows, targets, tokenizer):
    ids,(_,native) = base.data(reg,rows)
    paid, states, at_start, active_prefix = [], [], [], []
    for row in rows:
        raw = row['raw']
        branch = raw.get('continuation') or {}
        spent = len(row['original_state']['reasoning'])+len(branch.get('token_ids',[]))
        initial = [spent/768,*counts(branch.get('text',''))]
        ids_answer = (raw.get('answer') or {}).get('token_ids',[])
        active = len(ids_answer)>ANSWER_TOKENS
        visible = ids_answer[:ANSWER_TOKENS]
        text = tokenizer.decode(list(visible),skip_special_tokens=True)
        grams = [tuple(visible[i:i+4]) for i in range(len(visible)-3)]
        repeat = 1-len(set(grams))/max(1,len(grams))
        paid.append(spent)
        states.append(active)
        at_start.append(initial)
        active_prefix.append([*initial,*counts(text),repeat])
    return dict(ids=np.asarray(ids), y=np.asarray(targets), native=native, paid=np.asarray(paid),
                start=np.c_[native,at_start], active=np.asarray(states), prefix=np.c_[native,active_prefix])


def fit(data):
    active = data['active']
    y,spent = data['y'],data['paid']
    return dict(start=ridge.fit(data['start'],y-spent,REGULARIZATION),
        prefix=ridge.fit(data['prefix'][active],(y-spent-ANSWER_TOKENS)[active],REGULARIZATION))


def predictions(data, models, cap, base_model):
    paid = data['paid']
    return dict(native=np.clip(ridge.predict(base_model,data['native']),256,768+cap),
        start=paid+np.clip(ridge.predict(models['start'],data['start']),0,cap),
        prefix=paid+ANSWER_TOKENS+np.clip(ridge.predict(models['prefix'],data['prefix']),0,cap-ANSWER_TOKENS))


def report(table, pred):
    active = table['active']
    y,spent = table['y'],table['paid']
    partial = spent[active]+ANSWER_TOKENS
    return dict(fallback_states=len(active), states_active_at_128=int(active.sum()),
        active_questions=len(set(table['ids'][active])),
        all_fallback={k:ridge.measures(pred[k],y) for k in ('native','start')},
        matched_active={k:dict(total=ridge.measures(v[active],y[active]),
                remaining=ridge.measures(np.maximum(0,v[active]-partial),y[active]-partial))
            for k,v in pred.items()})


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    state = json.loads((study.OUTPUT/'manifest.json').read_text())
    assert state['status']=='running' and not (study.OUTPUT/'AUDIT.json').exists()
    current = verify_inputs(study.REG,digest(study.REG))
    policy = tuple(current['later_policy'])
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    decisions = json.loads((source.ROOT/'DECISIONS.json').read_text())
    panels = []
    for label in source.PANELS:
        _,seeds,rows = source.development.history(label)
        qids,_,record = source.panel(label)
        index = {q:i for i,q in enumerate(qids)}
        selected = source.FULL_MENU.index(policy)
        rows = [r for r in rows if decisions[label][r['problem_id']][0]=='fallback']
        tokens = [record[index[r['problem_id']],seeds.index(r['seed']),selected,1] for r in rows]
        reg = source.late.old.REG if label=='old400' else source.late.earlier.REG
        panels.append(make_table(reg,rows,tokens,tokenizer))
    combined = {k:np.concatenate([p[k] for p in panels]) for k in panels[0]}
    groups = sorted(set(combined['ids']),key=lambda q:sha256(f'finalization-cost|{q}'.encode()).digest())
    fold_id = {q:i%5 for i,q in enumerate(groups)}
    fold = np.asarray([fold_id[q] for q in combined['ids']])
    cap = policy[0]+source.late.RETRY
    forecasts = {k:np.empty(len(fold)) for k in ('native','start','prefix')}
    for j in range(5):
        train = {k:v[fold!=j] for k,v in combined.items()}
        held = {k:v[fold==j] for k,v in combined.items()}
        native = ridge.fit(train['native'],train['y'],REGULARIZATION)
        for k,v in predictions(held,fit(train),cap,native).items():
            forecasts[k][fold==j] = v
    pre = json.loads((study.ROOT/'COST_FORECAST.json').read_text())['models'][STAGE]['model']
    files = (study.REG, source.REG, source.OUTPUT/'AUDIT.json', TOKENIZER, Path(__file__),
             study.ROOT/'COST_FORECAST.json', source.ROOT/'DECISIONS.json')
    doc = dict(locked=utc(), completed_states_at_start=state['states'], held_outcomes_loaded=False,
        training_questions=len(groups), models=fit(combined), native_comparator=pre, cap=cap,
        grouped_development=report(combined,forecasts),
        design='Predict remaining generated tokens after the already paid Q action and after 128 '
               'answer tokens. Compare all available stages on active answers at token 128. '
               'All forecasts are observational and do not change policy execution.',
        sha256={str(p):digest(p) for p in files})
    write(LOCK,doc)
    print(json.dumps(doc['grouped_development'],indent=2))


def audit():
    frozen = verify_inputs(LOCK,digest(LOCK))
    plan = verify_inputs(study.REG,digest(study.REG))
    evidence = json.loads((study.OUTPUT/'AUDIT.json').read_text())
    rows = []
    for p,_,_ in study.prepared_batches(plan):
        assert digest(p)==evidence['batch_hashes'][str(p)]
        d = json.loads(p.read_text())
        rows.extend(r for r in d['arms']['candidate']['rows'] if 'original_state' in r)
    assert len(rows)==2*len({r['problem_id'] for r in rows})
    table = make_table(study.REG,rows,[r['output_tokens'] for r in rows],Tokenizer.from_file(str(TOKENIZER)))
    preds = predictions(table,frozen['models'],frozen['cap'],frozen['native_comparator'])
    result = dict(created=utc(),locked_sha256=digest(LOCK),audited_sha256=digest(study.OUTPUT/'AUDIT.json'),
                  **report(table,preds))
    write(OUT,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('freeze','audit'))
    {'freeze':freeze,'audit':audit}[parser.parse_args().mode]()
