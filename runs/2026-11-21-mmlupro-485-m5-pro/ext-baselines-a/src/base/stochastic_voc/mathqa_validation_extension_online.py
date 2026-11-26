"""Run the selected earlier-cap policy on the disjoint MathQA extension."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import mathqa_budgeted_cascade_development as screen
from stochastic_voc import mathqa_validation_replication as prior
from stochastic_voc import reserve_mathqa_validation_extension as exposure
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import Generation, derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import verification


ROOT = exposure.ROOT
OUTPUT = prior.OUTPUT.with_name('stochastic-'+exposure.NAME+'-metal')
REG = ROOT/'REGISTRATION.json'
SEEDS = (101971,101977)
PROGRAMS = ('existing','expanded','projected','two_projected')
BACKEND = Path('work/p12-mlx-backend.py')


class MismatchCap(prior.AnswerCap):
    """Retire a live finalization at 640 tokens when its arithmetic check fails."""

    def __init__(self, backend):
        super().__init__(backend,768)
        spec = spec_from_file_location('extension_native_backend',BACKEND)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        self.impl = module

    def generate_many(self, requests):
        if not requests or all(r[3] for r in requests):
            return self.backend.generate_many(requests)
        requests = [r if r[3] else (r[0],min(r[1],self.limit),*r[2:]) for r in requests]
        if len(requests)>16 or any(len(r[0])+r[1]>self.context_limit for r in requests):
            raise ValueError('Unregistered extension batch or context length')
        start = perf_counter()
        impl = self.impl
        generator = impl.BatchGenerator(self.backend.model,completion_batch_size=16,
                                        prefill_batch_size=min(8,len(requests)))
        tokens,finished,elapsed = {},{},{}
        try:
            uids = generator.insert([r[0] for r in requests],max_tokens=[r[1] for r in requests],
                samplers=[impl.sampler(r[2],r[4] if len(r)>4 and r[4] is not None else self.sampling) for r in requests],
                stop_sequences=[impl.StopSequences([[i] for i in self.eos_ids+([self.think_end] if r[3] else [])])
                                for r in requests])
            tokens = {uid:[] for uid in uids}
            details = dict(zip(uids,requests,strict=True))
            while len(finished)<len(uids):
                step = generator.next_generated()
                if not step:
                    raise RuntimeError('Generator ended before the extension batch completed')
                retire = []
                for reply in step:
                    uid = reply.uid
                    tokens[uid].append(reply.token)
                    reason = reply.finish_reason
                    r = details[uid]
                    if reason is None and not r[3] and len(tokens[uid])==640:
                        text = self.tokenizer.decode(tokens[uid],skip_special_tokens=True)
                        check = verification(text)
                        if check and not check['valid']:
                            retire.append(uid)
                            reason = 'length'
                    if reason:
                        elapsed[uid] = perf_counter()-start
                        if reason=='stop':
                            reason = 'think_end' if r[3] and tokens[uid][-1]==self.think_end else 'eos'
                        finished[uid] = reason
                if retire:
                    generator.remove(retire)
            impl.mx.synchronize(generator.stream)
        finally:
            generator.close()
        return [Generation(tokens[i],self.tokenizer.decode(tokens[i],skip_special_tokens=True),finished[i],elapsed[i])
                for i in uids]


def programs(cohort,plan):
    time_index = perf_counter()
    templates = screen.early.projections.verified_projections()
    index_seconds = perf_counter()-time_index
    prior_plan = verify_inputs(screen.early.REG,digest(screen.early.REG))
    results,timing = [],[]
    for _ in SEEDS:
        start = perf_counter()
        questions,routes = screen.early.routes(cohort,prior_plan['arithmetic_rule'],templates)
        if plan['selected'][1]:
            levels = plan['projection_thresholds']
            for row in questions:
                q = row['id']
                if routes[q][0]!='fallback':
                    continue
                value,*signals = screen.lower.quantity.propose(row['question'],*templates)
                if value is not None and all(x>=p for x,p in zip(signals,levels,strict=True)):
                    routes[q] = ['two_projected',str(value)]
        results.append(routes)
        timing.append(perf_counter()-start)
    assert results[0]==results[1]
    return dict(programs=results[0],selection_seconds=timing,projection_index_seconds=index_seconds)


def budget_models(decision):
    templates = screen.early.projections.verified_projections()
    knobs = verify_inputs(screen.REG,digest(screen.REG))['projected_omission_thresholds']
    cols,values,groups = [],[],[]
    for label in screen.early.PANELS:
        _,seeds,traces = screen.early.development.history(label)
        ids,_,arms = screen.score_panel(label,{'projected_omission_thresholds':knobs},templates)
        index = {q:i for i,q in enumerate(ids)}
        output = arms[tuple(decision)]
        kept = [r for r in traces if output[index[r['problem_id']],seeds.index(r['seed']),1]>0]
        reg = screen.late.old.REG if label=='old400' else screen.late.earlier.REG
        keys,x = prior.forecast.data(reg,kept)
        cols.append(x)
        groups.extend(keys)
        values.extend(output[index[r['problem_id']],seeds.index(r['seed']),1] for r in kept)
    cap = int(decision[0].split('_')[0])
    if decision[0]=='640_restart_on_mismatch':
        cap = 768
    max_out = 768+cap+screen.late.RETRY*(2 if decision[0].endswith('_cascade') else 1)
    groups,target = np.asarray(groups),np.asarray(values)
    assert len(groups)==len(target)==2*len(set(groups))
    fold = np.asarray([int.from_bytes(sha256(('extension-cost|'+q).encode()).digest()[:4],'big')%5 for q in groups])
    result = {}
    for c,stage in enumerate(('query','prefix_and_q_action')):
        x = np.concatenate([p[c] for p in cols])
        out = np.empty(len(target))
        for i in range(5):
            held = fold==i
            fit = prior.forecast.cost.fit(x[~held],target[~held],48.)
            out[held] = np.clip(prior.forecast.cost.predict(fit,x[held]),256,max_out)
        result[stage] = dict(model=prior.forecast.cost.fit(x,target,48.),old_fold_wape=prior.forecast.cost.measures(out,target)['wape'])
    return dict(models=result,max_output=max_out,older_fallback_questions=len(set(groups)))


def register():
    if REG.exists():
        raise FileExistsError(REG)
    source = screen.OUT/'AUDIT.json'
    fit = json.loads(source.read_text())
    assert fit['registration_sha256']==digest(screen.REG)
    assert all(min(x['seed_deltas'])>=.001 for x in fit['fitted'])
    tested = verify_inputs(screen.REG,digest(screen.REG))
    previous = verify_inputs(prior.REG,digest(prior.REG))
    receipt = ROOT/'EXPOSURE_AUDIT.json'
    reservation = json.loads(receipt.read_text())
    cohort = ROOT/f'cohort{reservation["questions"]}.jsonl'
    ids = [r['id'] for r in read_jsonl(cohort)]
    assert len(ids)==len(set(ids))==896 and set(ids).isdisjoint(previous['ids'])
    assert digest(cohort)==reservation['cohort_sha256']
    for file,checksum in reservation['previous_cohorts_sha256'].items():
        assert digest(file)==checksum and set(ids).isdisjoint(r['id'] for r in read_jsonl(Path(file)))
    plan = dict(locked=utc(), ids=ids, seeds=SEEDS, selected=fit['selected'], original=previous['original'],
        projection_thresholds=tested['projected_omission_thresholds'], new_model_outputs_opened=False,
        minimum_accuracy_delta_per_seed=.001, token_target=.50,
        design='Freeze the earlier-panel winner before the 896 independently reserved questions are '
               'generated. Randomize the order of complete actual runs within each paired eight-question '
               'hardware batch. Preserve original Q actions on generative paths. Count native prefixes, '
               'both potential late actions, routing and arithmetic startup. Validate by whole questions.')
    run = ROOT/'run.json'
    settings = json.loads((prior.ROOT/'run.json').read_text())
    settings.update(name=exposure.NAME,seeds=SEEDS)
    settings['data']['path'] = cohort.name
    write(run,settings)
    controller = ROOT/'controller.json'
    controller.write_bytes((prior.ROOT/'controller.json').read_bytes())
    rules = ROOT/'PROGRAM_DECISIONS.json'
    write(rules,programs(cohort,plan))
    costs = ROOT/'COST_FORECAST.json'
    write(costs,budget_models(fit['selected']))
    files = (Path(__file__),BACKEND, prior.REG, screen.REG, source, cohort, receipt, run, controller, rules, costs,
             Path(prior.__file__),Path(screen.__file__),Path(screen.lower.quantity.__file__))
    plan['sha256'] = {str(p):digest(p) for p in files}
    write(REG,plan)
    print(json.dumps(dict(questions=len(ids),policy=fit['selected'],seeds=SEEDS,registration_sha256=digest(REG))))


def late_input(row,problem,backend,cap):
    state = row['original_state']
    canonical = {**state,'prompt':list(state['prompt']),'reasoning':list(state['reasoning'])}
    return screen.early.capped(dict(row,original_state=canonical),problem,backend,cap)


def finish_late(backend,items,action,ledger,route):
    if not items:
        return
    outcomes = screen.late.pursue(backend,items,action)
    for (row,_,_),branch in zip(items,outcomes,strict=True):
        row['ledger'][ledger] = branch['tokens']
        row[ledger+'_branch'] = branch
        row.update(route=route,correct=branch['correct'],output_tokens=sum(row['ledger'].values()))


def candidate(backend, adaptive, router, pairs, programs, name):
    cap,mode = name.split('_',1)
    initial_cap = 768 if adaptive else int(cap)
    rows = prior.candidate(adaptive or backend,router,pairs,programs,initial_cap,'verify')
    follow = []
    for (problem,_),row in zip(pairs,rows,strict=True):
        if mode=='cascade' and row['route']=='late_verify' and row['late_intervention']['accepted'] is None:
            follow.append((row,problem,late_input(row,problem,backend,initial_cap)))
        elif adaptive and row['route']=='fallback':
            answer = row['raw']['answer']
            if answer and answer['finish_reason']=='length' and len(answer['token_ids'])==640:
                info = late_input(row,problem,backend,640)
                assert info['check'] and not info['check']['valid']
                if info['option']:
                    row.update(route='option_at_cap',terminal=info['option'],correct=prior.short.score(problem,info['option']))
                else:
                    follow.append((row,problem,info))
    finish_late(backend,follow,'restart','restart','verify_then_restart' if mode=='cascade' else 'early_restart')
    return rows


def groups(plan):
    for i in range(0,len(plan['ids']),8):
        ids = plan['ids'][i:i+8]
        for seed in SEEDS:
            yield OUTPUT/f'batches/{i//8:03d}-{seed}.json',ids,seed


def collect(plan, routing):
    backend,router,bank = prior.factory.backend_for(REG,plan)
    policy = plan['selected'][0]
    adapted = MismatchCap(backend) if policy=='640_restart_on_mismatch' else None
    file = OUTPUT/'manifest.json'
    states = json.loads(file.read_text()) if file.exists() else dict(started=utc())
    states.update(status='running', states=0, errors=0,target=2*len(bank), registration=digest(REG), model=backend.metadata)
    screen.late.old.atomic(file,states)
    try:
        prompt=backend.prepare('What is one plus two?')
        backend.generate_many([(prompt,24,101983+i,True) for i in range(8)])
        for path,ids,seed in groups(plan):
            if path.exists():
                data = json.loads(path.read_text())
                assert data['ids']==ids and data['seed']==seed and data['registration']==digest(REG)
            else:
                pairs = [(bank[q],seed) for q in ids]
                order = list(prior.ARMS)
                random.Random(derived_seed(seed,','.join(ids),exposure.NAME)).shuffle(order)
                evidence = {}
                for arm in order:
                    start = perf_counter()
                    rows = (prior.short.original(backend,router,pairs) if arm=='original70' else
                            candidate(backend,adapted,router,pairs,routing,policy))
                    evidence[arm] = dict(rows=rows,wall=perf_counter()-start)
                screen.late.old.atomic(path,dict(ids=ids,seed=seed,order=order,arms=evidence,registration=digest(REG)))
            states['states'] += len(ids)
            screen.late.old.atomic(file,states)
            print(json.dumps(dict(states=states['states'],target=states['target'])),flush=True)
        states['status']='complete'
        states.pop('error',None)
    except BaseException as exc:
        states.update(status='interrupted',errors=1,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        states['updated']=utc()
        screen.late.old.atomic(file,states)


def regrade(d, problem):
    if d['route'] in PROGRAMS:
        tokens,output = 0,d['prediction']
    else:
        raw = d['raw']
        tokens = len(d['original_state']['reasoning'])+sum(len((raw.get(k) or {}).get('token_ids',[]))
                                                         for k in ('answer','continuation'))
        output = (raw.get('answer') or {}).get('text','')
        if d['route']=='option_at_cap':
            output = d['terminal']
        for key in ('late_intervention','restart_branch'):
            if key in d:
                branch = d[key]
                spent = branch['prefix_tokens']+len(branch['answer']['token_ids'])
                assert spent==branch['tokens']<=screen.late.RETRY
                tokens+=spent
                output=branch['accepted'] or ''
    correct = prior.short.score(problem,output)
    assert d['correct']==correct and d['output_tokens']==tokens==sum(d['ledger'].values())
    return int(correct),tokens


def audit(plan, routing):
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings

    cfg,_ = settings(ROOT/'controller.json')
    bank = {p.id:p for p in load_problems(cfg.data)[0]}
    total = len(bank)
    n = total//8
    observed = np.zeros((n,2,2,3))
    authority, counts = {},Counter()
    fallback = []
    for i,(p,ids,seed) in enumerate(groups(plan)):
        b = json.loads(p.read_text())
        assert b['ids']==ids and b['seed']==seed and b['registration']==digest(REG)
        authority[str(p)] = digest(p)
        for j,arm in enumerate(prior.ARMS):
            partial = b['arms'][arm]
            rows = partial['rows']
            assert [r['problem_id'] for r in rows]==ids and all(r['seed']==seed for r in rows)
            values = [regrade(r,bank[q]) for q,r in zip(ids,rows,strict=True)]
            correct,tokens = np.asarray(values).sum(axis=0)
            observed[i//2,i%2,j] = correct,tokens,partial['wall']
            if j:
                counts.update(r['route'] for r in rows)
                fallback.extend(r for r in rows if r['route'] not in PROGRAMS)
    index = routing['projection_index_seconds']
    observed[:,:,1,2] += (np.asarray(routing['selection_seconds'])[None,:]+index/2)/n
    mean = observed.sum(axis=(0,1))/(2*total)
    delta = observed[:,:,1]-observed[:,:,0]
    blocks = observed.sum(axis=1)/(2*8)
    rng = np.random.default_rng(101987)
    boot = blocks[rng.integers(n,size=(20000,n))].mean(axis=1)
    ci = lambda x: np.quantile(x,[.025,.975]).tolist()
    models = json.loads((ROOT/'COST_FORECAST.json').read_text())
    _,cols = prior.forecast.data(REG,fallback)
    actual = np.asarray([r['output_tokens'] for r in fallback])
    forecasts = {s:prior.forecast.cost.measures(np.clip(prior.forecast.cost.predict(m['model'],x),256,models['max_output']),actual)
                 for (s,m),x in zip(models['models'].items(),cols,strict=True)}
    report = dict(questions=total,states=2*total,regraded_outputs=4*total,policy=plan['selected'],
        original_accuracy=float(mean[0,0]),candidate_accuracy=float(mean[1,0]),
        accuracy_delta=float(mean[1,0]-mean[0,0]),accuracy_ci95=ci(boot[:,1,0]-boot[:,0,0]),
        seed_accuracy_deltas=(delta[:,:,0].sum(axis=0)/total).tolist(),
        original_tokens=float(mean[0,1]),candidate_tokens=float(mean[1,1]),saving=float(1-mean[1,1]/mean[0,1]),
        token_ci95=ci(1-boot[:,1,1]/boot[:,0,1]),original_seconds=float(mean[0,2]),candidate_seconds=float(mean[1,2]),
        wall_saving=float(1-mean[1,2]/mean[0,2]),wall_ci95=ci(1-boot[:,1,2]/boot[:,0,2]),
        routes=dict(counts), registration_sha256=digest(REG), cost_forecast=forecasts,
        batch_hashes=authority)
    screen.late.old.atomic(OUTPUT/'AUDIT.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='batch_hashes'},indent=2))


def run():
    plan = verify_inputs(REG,digest(REG))
    decisions = json.loads((ROOT/'PROGRAM_DECISIONS.json').read_text())
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/'batches').mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan,decisions['programs'])
        audit(plan,decisions)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().mode]()
