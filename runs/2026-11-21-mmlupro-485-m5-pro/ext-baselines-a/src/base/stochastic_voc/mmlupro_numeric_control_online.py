"""Test frozen Q and bounded finalization on questions with variable choice counts."""

import argparse
from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import mathqa_validation_extension_online as parent
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, settings
from voc_controller.state import verification


ROOT = Path('research/stochastic_voc/mmlupro-numeric-math-v1')
OUTPUT = Path('outputs/stochastic-mmlupro-numeric-math-v1-metal')
REG = ROOT/'REGISTRATION.json'
SEEDS = (102091,102097)
LATE = parent.screen.late
ARMS = parent.prior.ARMS
CAP = 640
short = parent.prior.short
atomic = LATE.old.atomic


def read(path):
    return json.loads(path.read_text())


def choice(problem, box):
    if box is None:
        return None
    options = problem.question.rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.')
    matches = [value for value in options.split(', ') if grade_answer(box,value,'numeric_v2').correct]
    return LATE.LEADING+matches[0]+'}' if len(matches)==1 else None


def rescue(backend, cases, restart=False):
    if not cases:
        return []
    name = 'restart' if restart else 'verify'
    seeds = [derived_seed(row['seed'],p.id,LATE.JOB+'-'+name) for row,p,_,_ in cases]
    paid = [0]*len(cases)
    prefixes = [prefix for _,_,prefix,_ in cases]
    if restart:
        queries = [(replace(p,question=p.question+'\nSolve again independently. Use short equations.'),seed)
                   for (_,p,_,_),seed in zip(cases,seeds,strict=True)]
        states = LATE.checkpoint(backend,queries,64)
        prefixes = [short.complete_state_input(backend,state) for state in states]
        paid = [len(state.reasoning) for state in states]
    sampling = replace(backend.sampling,temperature=.2)
    requests = []
    for (_,_,_,check),prefix,seed,tokens in zip(cases,prefixes,seeds,paid,strict=True):
        feedback = '\n\n'
        if check and not restart:
            feedback += f"Arithmetic check for {check['claim']}. The left side evaluates to {check['computed_left']}. "
        suffix = backend.encode(feedback+'Use the result to select the final numerical answer: '+LATE.LEADING)
        requests.append((prefix+suffix,LATE.RETRY-tokens,seed,sampling))
    answers = backend.generate_to_box(requests,leading=LATE.LEADING)
    result = []
    for (_,problem,_,_),generated,tokens in zip(cases,answers,paid,strict=True):
        accepted = choice(problem,short.complete_box(LATE.LEADING+generated.text))
        result.append(dict(accepted=accepted,correct=short.score(problem,accepted or ''),
            prefix_tokens=tokens,answer=asdict(generated),tokens=tokens+len(generated.token_ids)))
    return result


def candidate(backend, router, pairs):
    rows = short.original(parent.prior.AnswerCap(backend,CAP),router,pairs)
    needs = []
    for row,(problem,_) in zip(rows,pairs,strict=True):
        row['route'] = 'fallback'
        raw = row['raw']
        answer = raw['answer']
        if not answer or answer['finish_reason']!='length' or len(answer['token_ids'])!=CAP:
            continue
        text = answer['text']
        option = choice(problem,short.complete_box(text))
        if option:
            row.update(route='option_at_cap',terminal=option,correct=short.score(problem,option))
            continue
        state = row['original_state']
        prefix = list(state['prompt']+state['reasoning']) if raw['action']=='STOP' else raw['intervention_prefix_token_ids']
        needs.append((row,problem,prefix+raw['finalization_token_ids']+answer['token_ids'],verification(text)))
    restarts = []
    for case,result in zip(needs,rescue(backend,needs),strict=True):
        row = case[0]
        row['ledger']['late'] = result['tokens']
        row.update(route='late_verify',late_intervention=result,correct=result['correct'],
                   output_tokens=sum(row['ledger'].values()))
        if result['accepted'] is None:
            restarts.append(case)
    for (row,_,_,_),result in zip(restarts,rescue(backend,restarts,restart=True),strict=True):
        row['ledger']['restart'] = result['tokens']
        row.update(route='verify_then_restart',restart_branch=result,correct=result['correct'],
                   output_tokens=sum(row['ledger'].values()))
    return rows


def register():
    if REG.exists():
        raise FileExistsError(REG)
    source = ROOT/'EXPOSURE_AUDIT.json'
    appearance = read(source)
    cohort = ROOT/f'cohort{appearance["questions"]}.jsonl'
    assert digest(cohort)==appearance['cohort_sha256']
    original = verify_inputs(parent.REG,digest(parent.REG))['original']
    ids = [row['id'] for row in read_jsonl(cohort)]
    assert len(ids)==len(set(ids))==600
    run_config,controller = ROOT/'run.json',ROOT/'controller.json'
    config = read(parent.ROOT/'run.json')
    config.update(name=ROOT.name,seeds=SEEDS)
    config['data']['path'] = cohort.name
    write(run_config,config)
    controller.write_bytes((parent.ROOT/'controller.json').read_bytes())
    paths = (Path(__file__),source,cohort,run_config,controller,parent.REG,Path(LATE.__file__))
    write(REG,dict(created=utc(),ids=ids,seeds=SEEDS,original=original,output_cap=CAP,
        design='Evaluate the bounded-finalization component using the same frozen Q and reasoner. '
               'Both arms see the same full set of numeric options. Use VERIFY at a 640-token cap '
               'when no complete legal choice is available and RESTART after an invalid VERIFY. '
               'The comparison remains on the generative path. Record full emitted tokens and '
               'measured batch execution for two actual arms in randomized order.',
        sha256={str(p):digest(p) for p in paths}))


def batches(plan):
    for i in range(0,len(plan['ids']),8):
        ids = plan['ids'][i:i+8]
        for seed in SEEDS:
            yield OUTPUT/f'batches/{i//8:03d}-{seed}.json',ids,seed


def collect(plan):
    backend,router,bank = parent.prior.factory.backend_for(REG,plan)
    file = OUTPUT/'manifest.json'
    m = read(file) if file.exists() else dict(started=utc())
    lock = digest(REG)
    m.update(status='running',states=0,errors=0,target=2*len(bank),reg_sha256=lock,model=backend.metadata)
    atomic(file,m)
    try:
        probe = backend.prepare('What is seven plus nine?')
        backend.generate_many([(probe,24,102101+i,True) for i in range(8)])
        for path,ids,seed in batches(plan):
            if not path.exists():
                pairs = [(bank[q],seed) for q in ids]
                order = list(ARMS)
                random.Random(derived_seed(seed,','.join(ids),ROOT.name)).shuffle(order)
                arms = {}
                for arm in order:
                    begin = perf_counter()
                    rows = (short.original(backend,router,pairs) if arm=='original70' else
                            candidate(backend,router,pairs))
                    arms[arm] = dict(rows=rows,wall=perf_counter()-begin)
                atomic(path,dict(ids=ids,seed=seed,order=order,arms=arms,reg_sha256=lock))
            group = read(path)
            assert group['ids']==ids and group['seed']==seed and group['reg_sha256']==lock
            m['states']+=len(ids)
            atomic(file,m)
            print(json.dumps(dict(states=m['states'],target=m['target'])),flush=True)
        m['status']='complete'
        m.pop('error',None)
    except BaseException as error:
        m.update(status='interrupted',errors=1,error=f'{type(error).__name__}: {error}')
        raise
    finally:
        m['finished']=utc()
        atomic(file,m)


def audit(plan):
    cfg,_ = settings(ROOT/'controller.json')
    bank = {p.id:p for p in load_problems(cfg.data)[0]}
    groups = np.zeros((len(bank)//8,2,2,3))
    hashes = {}
    for i,(path,ids,seed) in enumerate(batches(plan)):
        record = read(path)
        assert record['ids']==ids and record['seed']==seed and record['reg_sha256']==digest(REG)
        hashes[str(path)]=digest(path)
        for j,arm in enumerate(ARMS):
            b = record['arms'][arm]
            rows = b['rows']
            assert [r['problem_id'] for r in rows]==ids and all(r['seed']==seed for r in rows)
            grades = [parent.regrade(r,bank[q]) for r,q in zip(rows,ids,strict=True)]
            groups[i//2,i%2,j] = *np.sum(grades,axis=0),b['wall']
    per_group = groups.sum(axis=1)/16
    mean = per_group.mean(axis=0)
    rng = np.random.default_rng(102109)
    n = len(per_group)
    sample = per_group[rng.integers(n,size=(20000,n))].mean(axis=1)
    ci = lambda values:np.quantile(values,[.025,.975]).tolist()
    p = dict(questions=len(bank),regraded_outputs=4*len(bank),tokens=mean[:,1].tolist(),
        accuracy=mean[:,0].tolist(),elapsed_seconds=mean[:,2].tolist(),
        accuracy_delta=float(mean[1,0]-mean[0,0]),accuracy_ci95=ci(sample[:,1,0]-sample[:,0,0]),
        seed_accuracy_delta=((groups[:,:,1,0]-groups[:,:,0,0]).sum(axis=0)/len(bank)).tolist(),
        token_saving=float(1-mean[1,1]/mean[0,1]),token_ci95=ci(1-sample[:,1,1]/sample[:,0,1]),
        elapsed_saving=float(1-mean[1,2]/mean[0,2]),elapsed_ci95=ci(1-sample[:,1,2]/sample[:,0,2]),
        batch_hashes=hashes,registration_sha256=digest(REG))
    atomic(OUTPUT/'AUDIT.json',p)
    print(json.dumps({k:v for k,v in p.items() if k!='batch_hashes'},indent=2))


def run():
    plan = verify_inputs(REG,digest(REG))
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/'batches').mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan)
        audit(plan)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().mode]()
