"""Measure both complete policies in randomized batches with new paired seeds."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import continuation_gate as factory
from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_late_actions_full_policy as selected
from stochastic_voc import mathqa_program_expansion_confirm as prior
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl


NAME = 'mathqa-late-actions-timed-v1'
OUTPUT = prior.OUTPUT.with_name(f'stochastic-{NAME}-metal')
INITIAL = prior.ROOT/'TIMED_LATE_ACTIONS_ADDENDUM.json'
REG = prior.ROOT/'TIMED_LATE_ACTIONS_RESUME.json'
SEEDS = (101839,101853)
ARMS = ('original70','arithmetic_and_verify','arithmetic_and_restart')
FOLLOWUP = dict(zip(late.ARMS,ARMS[1:],strict=True))


class CappedFinalization:
    """Keep native prefix and frozen Q action requests intact until finalization."""

    def __init__(self, backend):
        self.backend = backend

    def __getattr__(self,name):
        return getattr(self.backend,name)

    def generate_many(self,requests):
        capped=[r if r[3] else (r[0],min(r[1],late.CAP),*r[2:]) for r in requests]
        return self.backend.generate_many(capped)


def register():
    if REG.exists():
        raise FileExistsError(REG)
    policy=json.loads(selected.REG.read_text())
    results=json.loads((selected.OUTPUT/'AUDIT.json').read_text())
    assert policy['selected']==results['selected']=='always_verify'
    accuracy=results['comparisons'][results['selected']]['seed_deltas_vs_original']
    assert min(accuracy)>=selected.FLOOR
    sources=(Path(__file__),prior.REG,prior.ROOT/'PROGRAM_DECISIONS.json',late.REG,
        selected.REG,selected.OUTPUT/'AUDIT.json',INITIAL,prior.ROOT/'timed_late_actions_initial.py',
        OUTPUT.with_name(OUTPUT.name+'-preflight-interrupted')/'manifest.json')
    write(REG,dict(created_utc=utc(),seeds=list(SEEDS),full_448_question_cohort_reused=True,
        new_seed_primary_table_unopened=True,all_original_actions_preserved=True,gate='always_verify',
        recovery='The first live batch collected eight states before a tuple/list mismatch halted cap recovery. '
                 'The data are retained outside the repeat run. The compatibility fix normalizes prefix types. '
                 'Both seeds and every batch are rerun from scratch with the same policy and ordering.',
        measurements='Pair complete Original70 with arithmetic routing and capped generation. Randomize original '
                     'and arithmetic bundle order within every hardware batch. The two late actions use the same newly '
                     'measured capped prefix and receive independently timed executions in randomized order. Each '
                     'candidate pays the entire shared prefix plus its own added branch. CPU lookup is measured per seed. '
                     'Charge index build separately. Pair the two seeds in bootstraps over complete batch blocks.',
        scope='Repeated question cohort, new model generations and directly recorded batch time. Compare '
              'both seed accuracy deltas to the target of +0.1 percentage points versus Original70.',
        sha256={str(p):digest(p) for p in sources}))
    print(json.dumps(dict(registered=utc(),sha256=digest(REG),seeds=SEEDS)))


def opportunity(row):
    g=row['raw']['answer']
    return bool(g and g['finish_reason']=='length' and len(g['token_ids'])==late.CAP)


def paired_late_policies(backend,router,pairs,decisions,order):
    started=perf_counter()
    output={}
    fallback=[]
    for p,s in pairs:
        tag,value=decisions[p.id]
        if tag=='fallback':
            fallback.append((p,s))
        else:
            answer=r'\boxed{'+value+'}'
            output[p.id]=dict(problem_id=p.id,seed=s,route=tag,correct=short.score(p,answer),
                prediction=answer,output_tokens=0,ledger=dict(arithmetic=0))
    unfinished=[]
    if fallback:
        rows=short.original(CappedFinalization(backend),router,fallback)
        for (p,s),row in zip(fallback,rows,strict=True):
            row['route']='fallback_original'
            output[p.id]=row
            if opportunity(row):
                state=dict(row['original_state'])
                state['prompt']=list(state['prompt'])
                state['reasoning']=list(state['reasoning'])
                info=late.partial(backend,dict(row,original_state=state),p)
                if info['option']:
                    row.update(route='accept_box_at_cap',correct=short.score(p,info['option']),terminal=info['option'])
                else:
                    unfinished.append((row,p,info))
    shared=perf_counter()-started
    outcomes={}
    for arm in order:
        begun=perf_counter()
        actual=late.pursue(backend,unfinished,arm) if unfinished else []
        intervention=perf_counter()-begun if unfinished else 0.
        by_question=dict(output)
        for (row,p,detail),fresh in zip(unfinished,actual,strict=True):
            ledger=dict(row['ledger'],late_intervention=fresh['tokens'])
            by_question[p.id]=dict(row,ledger=ledger,route='late_'+arm,late_intervention=fresh,
                arithmetic_witness=detail['check'],correct=fresh['correct'],output_tokens=sum(ledger.values()))
        outcomes[FOLLOWUP[arm]]=dict(wall_seconds=shared+intervention,shared_seconds=shared,late_seconds=intervention,
            rows=[by_question[p.id] for p,s in pairs])
    return outcomes

def collect(plan,decisions):
    backend,router,bank=factory.backend_for(prior.REG,plan)
    regfile=OUTPUT/'manifest.json'
    if regfile.exists():
        m=json.loads(regfile.read_text())
    else:
        m=dict(started=utc())
    m.update(status='running',errors=0,states=0,target=2*len(bank),rule_sha256=digest(REG),model=backend.metadata)
    late.old.atomic(regfile,m)
    try:
        prompt=backend.prepare('What is one plus two?')
        backend.generate_many([(prompt,24,101887+i,True) for i in range(8)])
        for start in range(0,len(plan['ids']),8):
            ids=plan['ids'][start:start+8]
            for seed in SEEDS:
                dest=OUTPUT/f'batches/{start//8:03d}-{seed}.json'
                if dest.exists():
                    existing=json.loads(dest.read_text())
                    assert existing['registration_sha256']==digest(REG) and existing['ids']==ids
                    m['states']+=len(ids)
                    continue
                pairs=[(bank[q],seed) for q in ids]
                order=['original70','shared_late_candidates']
                random.Random(derived_seed(seed,str(start),NAME)).shuffle(order)
                late_order=list(late.ARMS)
                random.Random(derived_seed(seed,str(start),NAME+'-late')).shuffle(late_order)
                arms={}
                for arm in order:
                    if arm=='original70':
                        t0=perf_counter()
                        output=short.original(backend,router,pairs)
                        arms[arm]=dict(wall_seconds=perf_counter()-t0,rows=output)
                    else:
                        arms.update(paired_late_policies(backend,router,pairs,decisions,late_order))
                late.old.atomic(dest,dict(ids=ids,seed=seed,order=order,late_order=late_order,
                    arms=arms,registration_sha256=digest(REG)))
                m['states']+=len(ids)
                late.old.atomic(regfile,m)
                print(json.dumps(dict(states=m['states'],target=m['target'],seed=seed)),flush=True)
        m['status']='complete'
        m.pop('error',None)
    except BaseException as error:
        m.update(status='interrupted',errors=1,error=f'{type(error).__name__}: {error}')
        raise
    finally:
        m['last_update']=utc()
        late.old.atomic(regfile,m)


def audit(plan,ledger):
    count=len(plan['ids'])
    n=count//8
    values=np.empty((n,2,len(ARMS),3))
    paths={}
    routes={arm:Counter() for arm in ARMS[1:]}
    for group in range(n):
        expected=plan['ids'][group*8:(group+1)*8]
        for j,seed in enumerate(SEEDS):
            path=OUTPUT/f'batches/{group:03d}-{seed}.json'
            r=json.loads(path.read_text())
            assert r['ids']==expected and r['seed']==seed and r['registration_sha256']==digest(REG)
            paths[str(path)]=digest(path)
            for k,arm in enumerate(ARMS):
                trace=r['arms'][arm]
                batch=trace['rows']
                assert [row['problem_id'] for row in batch]==expected
                assert all(row['seed']==seed and row['output_tokens']==sum(row['ledger'].values()) for row in batch)
                values[group,j,k]=[sum(row['correct'] for row in batch),sum(row['output_tokens'] for row in batch),
                    trace['wall_seconds']]
                if k:
                    routes[arm].update(row['route'] for row in batch)
    values[:,:,1:,2]+=np.asarray(ledger['routing_seconds'])[None,:,None]/n
    points=values.sum(axis=(0,1))
    per_seed=values.sum(axis=0)
    rng=np.random.default_rng(104117)
    draw=values.sum(axis=1)[rng.integers(n,size=(20000,n))].sum(axis=1)
    def ci(metric):
        return np.quantile(metric,[.025,.975]).tolist()
    effects={}
    for k,arm in enumerate(ARMS[1:],1):
        effects[arm]=dict(
            candidate_accuracy=points[k,0]/(2*count),accuracy_delta=(points[k,0]-points[0,0])/(2*count),
            accuracy_ci95=ci((draw[:,k,0]-draw[:,0,0])/(2*count)),
            seed_accuracy_deltas=((per_seed[:,k,0]-per_seed[:,0,0])/count).tolist(),
            candidate_tokens=points[k,1]/(2*count),token_saving=1-points[k,1]/points[0,1],
            token_ci95=ci(1-draw[:,k,1]/draw[:,0,1]),
            candidate_wall_seconds=points[k,2],wall_saving=1-points[k,2]/points[0,2],
            wall_ci95=ci(1-draw[:,k,2]/draw[:,0,2]),routes=dict(routes[arm]))
    summary=dict(questions=count,states=2*count,seeds=list(SEEDS),
        original_accuracy=points[0,0]/(2*count),original_tokens=points[0,1]/(2*count),
        original_wall_seconds=points[0,2],independently_measured_lookup_seconds=sum(ledger['routing_seconds']),
        setup_seconds=ledger['setup_seconds'],comparisons=effects,registered_sha256=digest(REG),batch_hashes=paths)
    late.old.atomic(OUTPUT/'AUDIT.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='batch_hashes'},indent=2))


def run():
    verify_inputs(REG,digest(REG))
    plan=verify_inputs(prior.REG,digest(prior.REG))
    cohort=read_jsonl(prior.COHORT)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUTPUT/'ARITHMETIC_LOOKUP.json'
        if path.exists():
            result=json.loads(path.read_text())
        else:
            result=prior.route(cohort)
            reference=json.loads((prior.ROOT/'PROGRAM_DECISIONS.json').read_text())['decisions']
            assert result['decisions']==reference
            late.old.atomic(path,result)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan,result['decisions'])
        audit(plan,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().mode]()
