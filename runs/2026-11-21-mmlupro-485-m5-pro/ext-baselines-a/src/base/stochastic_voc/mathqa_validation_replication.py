"""Confirm the selected earlier-cap policy on a new MathQA question cohort."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import continuation_gate as factory
from stochastic_voc import mathqa_earlier_cap_development as dev
from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_late_actions_timed as paired
from stochastic_voc import mathqa_program_expansion_confirm as reference
from stochastic_voc import mathqa_validation_cost_forecast as forecast
from stochastic_voc import prepare_mathqa_validation_replication as data
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed


ROOT = data.ROOT
COHORT = ROOT/'cohort512.jsonl'
REG = ROOT/'REGISTRATION.json'
OUTPUT = reference.OUTPUT.with_name('stochastic-'+data.NAME+'-metal')
SEEDS = (101903,101917)
ARMS = ('original70','candidate')


class AnswerCap(paired.CappedFinalization):
    def __init__(self, backend, limit):
        super().__init__(backend)
        self.limit = limit

    def generate_many(self, requests):
        capped=[row if row[3] else (row[0],min(self.limit,row[1]),*row[2:]) for row in requests]
        return self.backend.generate_many(capped)


def register():
    if REG.exists():
        raise FileExistsError(REG)
    ids=[json.loads(line)['id'] for line in COHORT.read_text().splitlines()]
    expose=json.loads((ROOT/'EXPOSURE_AUDIT.json').read_text())
    assert digest(COHORT)==expose['cohort_sha256'] and len(ids)==512 and len(set(ids))==512
    trial=verify_inputs(dev.REG,digest(dev.REG))
    result=json.loads((dev.OUTPUT/'AUDIT.json').read_text())
    assert result['registration_sha256']==digest(dev.REG)
    assert all(min(r['seed_deltas'])>=.001 for r in result['fitted_results'].values())
    original=verify_inputs(reference.REG,digest(reference.REG))
    routes=[]
    start=perf_counter()
    templates=dev.projections.verified_projections()
    setup_time=perf_counter()-start
    lookup=[]
    for _ in SEEDS:
        start=perf_counter()
        _,programs=dev.routes(COHORT,trial['arithmetic_rule'],templates)
        lookup.append(perf_counter()-start)
        routes.append(programs)
    assert routes[0]==routes[1]
    receipt=ROOT/'PROGRAM_DECISIONS.json'
    write(receipt,dict(decisions=routes[0],selection_seconds=lookup,projection_index_setup_seconds=setup_time))
    cost_receipt=ROOT/'COST_FORECAST.json'
    write(cost_receipt,forecast.fit(result['selected']))
    config=json.loads((reference.ROOT/'run.json').read_text())
    config.update(name=data.NAME,seeds=list(SEEDS))
    config['data']['path']=COHORT.name
    write(ROOT/'run.json',config)
    (ROOT/'controller.json').write_bytes((reference.ROOT/'controller.json').read_bytes())
    files=(COHORT,ROOT/'EXPOSURE_AUDIT.json',receipt,cost_receipt,Path(forecast.__file__),ROOT/'run.json',ROOT/'controller.json',dev.REG,
        dev.OUTPUT/'AUDIT.json',Path(__file__),Path(dev.__file__),Path(late.__file__),Path(paired.__file__),reference.REG)
    write(REG,dict(created_utc=utc(),ids=ids,seeds=list(SEEDS),original=original['original'],
        later_policy=result['selected'],floor_per_seed=.001,results_opened=False,
        method='Preserve all Original70 actions. Route to a supported exact program when admitted. After the '
               'selected finalization limit, accept an available complete option or run the source-selected bounded '
               'late action. Independently run each arm with randomized order per whole hardware batch.',
        source_panel='Only the prior 400 and 512 older questions select the arithmetic and late-action settings.',
        sha256={str(p):digest(p) for p in files}))
    print(json.dumps(dict(questions=len(ids),threshold=result['selected'],seeds=SEEDS,
        routes=dict(Counter(tag for tag,_ in routes[0].values())),registration_sha256=digest(REG))))


def candidate(backend,router,pairs,route,limit,arm):
    output={}
    fallback=[]
    for problem,seed in pairs:
        source,value=route[problem.id]
        if source=='fallback':
            fallback.append((problem,seed))
        else:
            answer=r'\boxed{'+value+'}'
            output[problem.id]=dict(problem_id=problem.id,seed=seed,route=source,
                correct=short.score(problem,answer),prediction=answer,ledger=dict(arithmetic=0),output_tokens=0)
    incomplete=[]
    if fallback:
        measured=short.original(AnswerCap(backend,limit),router,fallback)
        for (problem,seed),row in zip(fallback,measured,strict=True):
            row['route']='fallback'
            output[problem.id]=row
            g=row['raw']['answer']
            if g and g['finish_reason']=='length' and len(g['token_ids'])==limit:
                before=dict(row['original_state'])
                before['prompt']=list(before['prompt'])
                before['reasoning']=list(before['reasoning'])
                observation=dev.capped(dict(row,original_state=before),problem,backend,limit)
                if observation['option']:
                    row.update(route='option_at_cap',terminal=observation['option'],
                        correct=short.score(problem,observation['option']))
                else:
                    incomplete.append((row,problem,observation))
    for (r,_,o),response in zip(incomplete,late.pursue(backend,incomplete,arm) if incomplete else [],strict=True):
        r['ledger']['late']=response['tokens']
        r.update(route='late_'+arm,late_intervention=response,check=o['check'],
            correct=response['correct'],output_tokens=sum(r['ledger'].values()))
    return [output[p.id] for p,s in pairs]


def prepared_batches(plan):
    for offset in range(0,len(plan['ids']),8):
        ids=plan['ids'][offset:offset+8]
        for seed in SEEDS:
            yield OUTPUT/f'batches/{offset//8:03d}-{seed}.json',ids,seed


def collect(plan,route):
    backend,router,bank=factory.backend_for(REG,plan)
    path=OUTPUT/'manifest.json'
    m=json.loads(path.read_text()) if path.exists() else dict(started=utc())
    m.update(status='running',states=0,errors=0,target=2*len(bank),registration=digest(REG),model=backend.metadata)
    late.old.atomic(path,m)
    try:
        prompt=backend.prepare('What is one plus two?')
        backend.generate_many([(prompt,24,101929+i,True) for i in range(8)])
        for file,ids,seed in prepared_batches(plan):
            if file.exists():
                record=json.loads(file.read_text())
                assert record['ids']==ids and record['registration_sha256']==digest(REG)
            else:
                pairs=[(bank[q],seed) for q in ids]
                order=list(ARMS)
                random.Random(derived_seed(seed,','.join(ids),data.NAME)).shuffle(order)
                measurements={}
                for arm in order:
                    start=perf_counter()
                    rows=(short.original(backend,router,pairs) if arm=='original70' else
                        candidate(backend,router,pairs,route,*plan['later_policy']))
                    measurements[arm]=dict(rows=rows,wall=perf_counter()-start)
                late.old.atomic(file,dict(ids=ids,seed=seed,order=order,arms=measurements,registration_sha256=digest(REG)))
            m['states']+=len(ids)
            late.old.atomic(path,m)
            print(json.dumps(dict(states=m['states'],target=m['target'],seed=seed)),flush=True)
        m['status']='complete'
        m.pop('error',None)
    except BaseException as error:
        m.update(status='interrupted',errors=1,error=f'{type(error).__name__}: {error}')
        raise
    finally:
        m['last_update']=utc()
        late.old.atomic(path,m)


def audit(plan,ledger):
    groups=len(plan['ids'])//8
    values=np.empty((groups,2,2,3))
    routes=Counter()
    hashes={}
    reviews=[]
    for i,(path,ids,seed) in enumerate(prepared_batches(plan)):
        d=json.loads(path.read_text())
        assert (d['ids'],d['seed'],d['registration_sha256'])==(ids,seed,digest(REG))
        hashes[str(path)]=digest(path)
        for j,arm in enumerate(ARMS):
            r=d['arms'][arm]
            rows=r['rows']
            assert ids==[row['problem_id'] for row in rows]
            assert all(row['seed']==seed and row['output_tokens']==sum(row['ledger'].values()) for row in rows)
            values[i//2,i%2,j]=[sum(row['correct'] for row in rows),sum(row['output_tokens'] for row in rows),r['wall']]
            if j:
                routes.update(row['route'] for row in rows)
                reviews.extend(rows)
    values[:,:,1,2]+=np.asarray(ledger['selection_seconds'])[None,:]/groups
    points=values.sum(axis=(0,1))
    per_seed=values.sum(axis=0)
    n=len(plan['ids'])
    rng=np.random.default_rng(101989)
    boot=values.sum(axis=1)[rng.integers(groups,size=(20000,groups))].sum(axis=1)
    def ci(score):
        return np.quantile(score,[.025,.975]).tolist()
    endpoint=dict(questions=n,states=2*n,seeds=list(SEEDS),routes=dict(routes),selected=plan['later_policy'],
        original_accuracy=points[0,0]/(2*n),candidate_accuracy=points[1,0]/(2*n),
        accuracy_delta=(points[1,0]-points[0,0])/(2*n),
        seed_accuracy_deltas=((per_seed[:,1,0]-per_seed[:,0,0])/n).tolist(),
        accuracy_ci95=ci((boot[:,1,0]-boot[:,0,0])/(2*n)),
        original_tokens=points[0,1]/(2*n),candidate_tokens=points[1,1]/(2*n),
        saving=1-points[1,1]/points[0,1],token_ci95=ci(1-boot[:,1,1]/boot[:,0,1]),
        original_wall_seconds=points[0,2],candidate_wall_seconds=points[1,2],
        wall_saving=1-points[1,2]/points[0,2],wall_ci95=ci(1-boot[:,1,2]/boot[:,0,2]),
        lookup_seconds=sum(ledger['selection_seconds']),registered_sha256=digest(REG),batch_hashes=hashes)
    frozen=json.loads((ROOT/'COST_FORECAST.json').read_text())
    endpoint['cost_forecast']=forecast.measure(REG,reviews,frozen)
    late.old.atomic(OUTPUT/'AUDIT.json',endpoint)
    print(json.dumps({k:v for k,v in endpoint.items() if k!='batch_hashes'},indent=2))


def run():
    plan=verify_inputs(REG,digest(REG))
    ledger=json.loads((ROOT/'PROGRAM_DECISIONS.json').read_text())
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan,ledger['decisions'])
        audit(plan,ledger)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[cli.parse_args().mode]()
