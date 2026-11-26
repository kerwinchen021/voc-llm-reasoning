"""Evaluate earlier bounded redirects on archived development prefixes."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import fcntl
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import continuation_gate as factory
from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_late_actions_full_policy as development
from stochastic_voc import mathqa_program_expansion_confirm as routing
from stochastic_voc import mathqa_projected_program_development as projections
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import verification


JOB = 'mathqa-earlier-cap-v1'
ROOT = routing.ROOT.with_name(JOB+'-development')
OUTPUT = routing.OUTPUT.with_name('stochastic-'+JOB+'-development-metal')
REG = ROOT/'REGISTRATION.json'
CAPS = (768,896)
PANELS = ('old400','old512')
FULL_MENU = tuple(product((*CAPS,late.CAP),late.ARMS))


def routes(cohort,rule,templates):
    records=read_jsonl(cohort)
    actions=routing.route(records)['decisions']
    similarity,consensus,roles=rule
    for row in records:
        q=row['id']
        if actions[q][0]=='fallback':
            value,lex,cons,local=projections.search(row['question'],*templates)
            if value is not None and lex>=similarity and cons>=consensus and local>=roles:
                actions[q]=['projected',str(value)]
    return records,actions


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    projection=projections.OUTPUT/'AUDIT.json'
    ledger=json.loads(projection.read_text())
    recipe=ledger['chosen_full_development_rule']
    assert recipe and all(min(g['seed_deltas'])>=.001 for g in ledger['added_arithmetic_quality'])
    templates=projections.verified_projections()
    decision={}
    for name in PANELS:
        cohort,_,_=development.history(name)
        _,decision[name]=routes(cohort,recipe,templates)
    ROOT.mkdir()
    write(ROOT/'DECISIONS.json',decision)
    used=(Path(__file__),projection,Path(projections.__file__),late.REG,Path(late.__file__),
          late.DEV/'AUDIT.json',development.REG,routing.REG,ROOT/'DECISIONS.json')
    write(REG,dict(created=utc(),panels=list(PANELS),caps=list(CAPS),new_data_untouched=True,
        arithmetic_rule=recipe,prices=dict(extra_generated_cap=late.RETRY,original_answer_cap=late.CAP),
        optimization='Whole arithmetic-and-late policy must improve at least 0.1 points in each seed on both '
                     'earlier panels. Among eligible candidates choose highest minimum generated-token savings. '
                     'Run a five-fold grouped screen and retain the prior upper cap if no learner is admissible.',
        timing_scope='Reuses exact archived control prefixes. The added branches are newly executed. '
                     'Existing archived late-cap branches supply the 1,024-token candidate.',
        sha256={str(p):digest(p) for p in used}))
    print(json.dumps(dict(locked=utc(),register_sha256=digest(REG),caps=CAPS)))


def capped(row,problem,backend,limit):
    original=row['raw']
    state=row['original_state']
    tokens=original['answer']['token_ids'][:limit]
    text=backend.tokenizer.decode(tokens,skip_special_tokens=True)
    prefix=state['prompt']+state['reasoning'] if original['action']=='STOP' else original['intervention_prefix_token_ids']
    return dict(prefix=prefix+original['finalization_token_ids']+tokens,
        option=late.usable_option(problem,short.complete_box(text)),check=verification(text))


def length(row):
    return len((row['raw']['answer'] or {}).get('token_ids',[]))


def collect(plan):
    decisions=json.loads((ROOT/'DECISIONS.json').read_text())
    for name in PANELS:
        _,seeds,all_rows=development.history(name)
        reg=late.old.REG if name=='old400' else late.earlier.REG
        backend,_,bank=factory.backend_for(reg,verify_inputs(reg,digest(reg)))
        for limit in CAPS:
            chosen=[r for r in all_rows if decisions[name][r['problem_id']][0]=='fallback' and length(r)>limit]
            for offset in range(0,len(chosen),8):
                path=OUTPUT/f'{name}-{limit}-{offset//8:03d}.json'
                rows=chosen[offset:offset+8]
                ids=[[r['problem_id'],r['seed']] for r in rows]
                if path.exists():
                    item=json.loads(path.read_text())
                    assert item['ids']==ids and item['sha256']==digest(REG)
                    continue
                cases=[(r,bank[r['problem_id']],capped(r,bank[r['problem_id']],backend,limit)) for r in rows]
                need=[item for item in cases if item[2]['option'] is None]
                order=list(late.ARMS)
                random.Random(derived_seed(seeds[0],f'{name}:{limit}:{offset}',JOB)).shuffle(order)
                sample, seconds={},{}
                for arm in order:
                    start=perf_counter()
                    sample[arm]=iter(late.pursue(backend,need,arm)) if need else iter([])
                    seconds[arm]=perf_counter()-start
                paired=[]
                for r,p,decision in cases:
                    answers={}
                    spent=r['output_tokens']-length(r)+limit
                    for arm in late.ARMS:
                        if decision['option'] is None:
                            evidence=next(sample[arm])
                            assert evidence['tokens']<=late.RETRY
                            h,t=bool(evidence['correct']),spent+evidence['tokens']
                        else:
                            evidence=dict(accepted=decision['option'],tokens=0)
                            h,t=short.score(p,decision['option']),spent
                        answers[arm]=dict(correct=h,tokens=t,branch=evidence)
                    paired.append(dict(id=p.id,seed=r['seed'],answers=answers))
                late.old.atomic(path,dict(ids=ids,limit=limit,records=paired,branch_seconds=seconds,sha256=digest(REG)))
                print(json.dumps(dict(panel=name,cap=limit,states=offset+len(rows),target=len(chosen))),flush=True)


def panel(name):
    cohort,seeds,rows=development.history(name)
    truth={p['id']:Fraction(p['answer']) for p in read_jsonl(cohort)}
    saved=json.loads((ROOT/'DECISIONS.json').read_text())[name]
    choices=defaultdict(dict)
    for limit in CAPS:
        for p in sorted(OUTPUT.glob(f'{name}-{limit}-*.json')):
            block=json.loads(p.read_text())
            assert block['sha256']==digest(REG)
            for r in block['records']:
                for arm,d in r['answers'].items():
                    choices[r['id'],r['seed']][limit,arm]=(d['correct'],d['tokens'])
    for p in sorted(late.DEV.glob(f'{name}-*.json')):
        for r in json.loads(p.read_text())['records']:
            for arm,d in r['arms'].items():
                choices[r['id'],r['seed']][late.CAP,arm]=(d['correct'],r['tokens_already_spent']+d['tokens'])
    ids=list(truth)
    indexes={q:i for i,q in enumerate(ids)}
    original=np.zeros((len(ids),2,2))
    outputs=np.zeros((len(ids),2,len(FULL_MENU),2))
    for r in rows:
        q,s=r['problem_id'],r['seed']
        index=(indexes[q],seeds.index(s))
        true=(r['correct'],r['output_tokens'])
        original[index]=true
        route,value=saved[q]
        for i,rule in enumerate(FULL_MENU):
            if route!='fallback':
                val=(Fraction(value)==truth[q],0)
            else:
                val=choices[q,s].get(rule,true)
                assert length(r)<=rule[0] or rule in choices[q,s]
            outputs[(*index,i)]=val
    return ids,original,outputs


def audit():
    tables=[panel(p) for p in PANELS]
    def metric(index,folds=None):
        result={}
        for label,(ids,original,candidate) in zip(PANELS,tables,strict=True):
            use=np.ones(len(ids),dtype=bool) if folds is None else np.asarray([folds[q] for q in ids])
            result[label]=projections.score(candidate[use,:,index],original[use])
        return result
    def select(mask):
        qualified=[]
        for i,rule in enumerate(FULL_MENU):
            m=metric(i,mask)
            if all(min(v['seed_deltas'])>=.001 for v in m.values()):
                qualified.append((min(v['token_saving'] for v in m.values()),i))
        return max(qualified)[1] if qualified else FULL_MENU.index((late.CAP,'verify'))
    groups={q:int.from_bytes(sha256((JOB+'|'+q).encode()).digest()[:4],'big')%5 for ids,_,_ in tables for q in ids}
    group_choice={i:select({q:fold!=i for q,fold in groups.items()}) for i in range(5)}
    held={}
    for label,(ids,original,candidate) in zip(PANELS,tables,strict=True):
        indexes=[group_choice[groups[q]] for q in ids]
        assigned=np.asarray([candidate[i,:,j] for i,j in enumerate(indexes)])
        held[label]=projections.score(assigned,original)
    choice=select(None)
    result=dict(created_utc=utc(),selected=list(FULL_MENU[choice]),fitted_results=metric(choice),
        held_fold_results=held,fold_rules={str(k):list(FULL_MENU[v]) for k,v in group_choice.items()},
        menu={f'{cap}-{arm}':metric(i) for i,(cap,arm) in enumerate(FULL_MENU)},registration_sha256=digest(REG))
    late.old.atomic(OUTPUT/'AUDIT.json',result)
    print(json.dumps(result,indent=2))


def run():
    plan=verify_inputs(REG,digest(REG))
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan)
        audit()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[p.parse_args().mode]()
