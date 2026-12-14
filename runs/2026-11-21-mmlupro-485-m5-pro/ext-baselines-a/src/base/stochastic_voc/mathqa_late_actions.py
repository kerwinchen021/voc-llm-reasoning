"""Measure bounded VERIFY and independent RESTART after a long native finalization."""

import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import continuation_gate as factory
from stochastic_voc import mathqa_continuation_development as archive
from stochastic_voc import mathqa_program_expansion_confirm as new
from stochastic_voc import mathqa_program_retrieval_confirm as earlier
from stochastic_voc import roundoff_mathqa_online as old
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_budgeted_online import checkpoint
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, settings
from voc_controller.state import verification


JOB = 'mathqa-late-actions-v1'
CAP = 1024
RETRY = 384
ARMS = ('verify', 'restart')
REG = new.ROOT/'LATE_ACTIONS_ADDENDUM.json'
DEV = new.OUTPUT.with_name(f'stochastic-{JOB}-development-metal')
TEST = new.OUTPUT.with_name(f'stochastic-{JOB}-confirm-metal')
SLOTS = ('always_verify','always_restart','arithmetic_check_gate')
LEADING = r'\boxed{'


def register():
    if REG.exists():
        raise FileExistsError(REG)
    stamp = json.loads((new.OUTPUT/'manifest.json').read_text())
    assert stamp['status'] == 'running' and not list((new.OUTPUT/'batches').glob('fallback-*.json'))
    sources = (new.REG, old.REG, earlier.REG, old.DEST/'AUDIT.json', earlier.OUTPUT/'AUDIT.json', Path(__file__))
    write(REG,dict(created_utc=utc(),held_states_at_lock=stamp['states'],held_fallback_states_present=False,
        inherited_actions=['STOP','CONTINUE','VERIFY','RESTART'],weights_frozen=True,
        gate=f'Keep the frozen original execution until its answer stage has consumed {CAP} tokens. '
             'If it remains active, retain a complete option already present, or request a bounded '
             'terminal VERIFY and an independently seeded scratch RESTART as counterfactuals.',
        selection='Evaluate complete output and accuracy for the three fixed redirect rules in two older '
                  'panels. Keep only a rule with strictly positive cost savings and nonnegative per-seed '
                  'accuracy relative to the unmodified route on both source panels. Choose the greatest '
                  'minimum relative saving. If none qualify, leave the new cohort untouched.',
        held='After freezing any development winner, evaluate on all new program-fallback questions. '
             'Compare archived continued execution with paired actual added branches. Keep arithmetic '
             'decisions unchanged. Time each newly measured option; the original remaining-suffix '
             'wall time is unobserved in this measurement. Report the fixed 50/50 distribution on '
             'the same newly observed branches as an expectation, not a third model execution.',
        caps=dict(original_answer=CAP,redirect=RETRY),sha256={str(p):digest(p) for p in sources}))
    print(json.dumps(dict(locked=utc(),completed_states=stamp['states'],registration=digest(REG))))


def dataset(name):
    if name == 'old400':
        reg = old.REG
        raw = [row for _,row in archive.archived(json.loads(reg.read_text()))]
        return reg,list(old.SEEDS),raw
    owner = earlier if name=='old512' else new
    reg = owner.REG
    manifest = json.loads((owner.OUTPUT/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    raw = [r for f in sorted((owner.OUTPUT/'batches').glob('fallback-*.json'))
           for r in json.loads(f.read_text())['rows']]
    return reg,list(owner.SEEDS),raw


def usable_option(problem, text):
    if text is None:
        return None
    choices = archive.numeric_choices(problem.question)
    matches = [value for value in choices.values() if grade_answer(text,value,'numeric_v2').correct]
    return LEADING+matches[0]+'}' if len(matches)==1 else None


def cap_reached(row):
    answer = row['raw']['answer']
    return bool(answer and len(answer['token_ids'])>CAP)


def partial(backend, row, problem):
    reading = row['raw']
    consumed = reading['answer']['token_ids'][:CAP]
    text = backend.tokenizer.decode(consumed,skip_special_tokens=True)
    option = usable_option(problem,short.complete_box(text))
    initial = row['original_state']
    prefix = (initial['prompt']+initial['reasoning'] if reading['action']=='STOP'
              else reading['intervention_prefix_token_ids'])
    prefix = prefix+reading['finalization_token_ids']+consumed
    check = verification(text)
    return dict(prefix=prefix,option=option,check=check,
        route='verify' if check and not check['valid'] else 'restart')


def pursue(backend, cases, arm):
    opts = replace(backend.sampling, temperature=.2)
    seeds = [derived_seed(row['seed'],problem.id,JOB+'-'+arm) for row,problem,_ in cases]
    ledger = np.zeros(len(cases),dtype=int)
    prompts = [p['prefix'] for _,_,p in cases]
    if arm == 'restart':
        prompts = []
        pairs = [(replace(p,question=p.question+'\nSolve again independently. Use short equations.'), seed)
                 for (_,p,_),seed in zip(cases,seeds,strict=True)]
        states = checkpoint(backend,pairs,64)
        for i,state in enumerate(states):
            ledger[i] = len(state.reasoning)
            prompts.append(short.complete_state_input(backend,state))
    requests = []
    for prompt,seed,paid,(_,_,detail) in zip(prompts,seeds,ledger,cases,strict=True):
        verify = detail['check'] if arm=='verify' else None
        feedback = (f"\n\nArithmetic check for {verify['claim']}. "
                    f"The left side evaluates to {verify['computed_left']}. " if verify else "\n\n")
        suffix = backend.encode(feedback+"Use the result to select the final numerical answer: "+LEADING)
        requests.append((prompt+suffix,RETRY-int(paid),seed,opts))
    answers = backend.generate_to_box(requests,leading=LEADING)
    output = []
    for result,paid,(_,problem,_) in zip(answers,ledger,cases,strict=True):
        text = usable_option(problem,short.complete_box(LEADING+result.text))
        output.append(dict(accepted=text,correct=short.score(problem,text or ''),prefix_tokens=int(paid),
                         answer=asdict(result),tokens=int(paid)+len(result.token_ids)))
    return output


def collect(plan, name, destination):
    reg,seeds,rows = dataset(name)
    backend,_,bank = factory.backend_for(reg,verify_inputs(reg,digest(reg)))
    selected = [r for r in rows if cap_reached(r)]
    destination.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(selected),8):
        out = destination/f'{name}-{start//8:03d}.json'
        group = selected[start:start+8]
        ids = [[r['problem_id'],r['seed']] for r in group]
        if out.exists():
            prev = json.loads(out.read_text())
            assert prev['ids']==ids and prev['registration_sha256']==digest(REG)
            continue
        start_plan = perf_counter()
        cases = [(r,bank[r['problem_id']],partial(backend,r,bank[r['problem_id']])) for r in group]
        planning = perf_counter()-start_plan
        needed = [c for c in cases if c[2]['option'] is None]
        arms = list(ARMS)
        random.Random(derived_seed(seeds[0],str(start),JOB+name)).shuffle(arms)
        traces, times = {}, {}
        for arm in arms:
            begun = perf_counter()
            traces[arm] = iter(pursue(backend,needed,arm)) if needed else iter([])
            times[arm] = perf_counter()-begun
        claims = []
        for row,problem,detail in cases:
            option = detail['option']
            alternatives = ({arm:next(traces[arm]) for arm in ARMS} if option is None else
                            {arm:dict(tokens=0,accepted=option,correct=short.score(problem,option)) for arm in ARMS})
            charged = row['output_tokens']-len(row['raw']['answer']['token_ids'])+CAP
            assert charged >= CAP and all(0<=item['tokens']<=RETRY for item in alternatives.values())
            claims.append(dict(id=problem.id,seed=row['seed'],rule_choice=detail['route'],
                original_correct=row['correct'],original_tokens=row['output_tokens'],tokens_already_spent=charged,
                accepted_initial_box=option,arithmetic_witness=detail['check'],arms=alternatives))
        assert all(next(t,None) is None for t in traces.values())
        old.atomic(out,dict(ids=ids,records=claims,new_branch_wall_seconds=times,
                           planning_seconds=planning,registration_sha256=digest(REG)))
        print(json.dumps(dict(panel=name,paired_replacement_states=start+len(group),total=len(selected))),flush=True)


def analyze(name, destination):
    reg,seeds,rows = dataset(name)
    changes, times = {}, {k:0. for k in (*ARMS,'planning')}
    for path in sorted(destination.glob(f'{name}-*.json')):
        batch = json.loads(path.read_text())
        assert batch['registration_sha256']==digest(REG)
        for arm in ARMS:
            times[arm]+=batch['new_branch_wall_seconds'][arm]
        times['planning']+=batch['planning_seconds']
        for r in batch['records']:
            key = r['id'],r['seed']
            assert key not in changes
            changes[key] = r
    assert set(changes)=={(r['problem_id'],r['seed']) for r in rows if cap_reached(r)}
    route = json.loads((new.ROOT/'PROGRAM_DECISIONS.json').read_text())['decisions'] if name=='fresh448' else {}
    initial_gold = {p['id']:Fraction(p['answer']) for p in read_jsonl(new.COHORT)} if route else {}
    table = {}
    choices = {}
    for row in rows:
        key = row['problem_id'],row['seed']
        correct, tokens = row['correct'],row['output_tokens']
        record = {policy:np.asarray([correct,tokens],dtype=float) for policy in ('original','gate_base',*SLOTS,'fixed_random')}
        if key in changes:
            d = changes[key]
            assert d['original_correct']==correct and d['original_tokens']==tokens
            for arm in ARMS:
                a = d['arms'][arm]
                record[f'always_{arm}'][:] = [a['correct'],d['tokens_already_spent']+a['tokens']]
            record['arithmetic_check_gate'][:] = record['always_'+d['rule_choice']]
            record['fixed_random'][:] = (record['always_verify']+record['always_restart'])/2
        table.setdefault(key[0],{})[key[1]] = record
    if route:
        # The unchanged arithmetic strata form part of the full paired deployment comparison.
        for path in sorted((new.OUTPUT/'batches').glob('*.json')):
            for r in json.loads(path.read_text())['rows']:
                q,s = r['problem_id'],r['seed']
                if route[q][0]=='fallback':
                    continue
                assert q not in table or s not in table[q]
                actual = [r['correct'],r['output_tokens']]
                arithmetic = [Fraction(route[q][1])==initial_gold[q],0]
                table.setdefault(q,{})[s] = {policy:np.asarray(actual if policy=='original' else arithmetic,dtype=float)
                    for policy in ('original','gate_base',*SLOTS,'fixed_random')}
    assert all(set(seeds)==set(result) for result in table.values())
    def vectors(tag):
        return np.asarray([[row[s][tag] for s in seeds] for row in table.values()])
    full, base = vectors('original'),vectors('gate_base')
    for tag in (*SLOTS,'fixed_random'):
        actual = vectors(tag)
        seed_delta = (actual[:,:,0]-base[:,:,0]).mean(axis=0)
        saving = float(1-actual[:,:,1].sum()/base[:,:,1].sum())
        boot = np.random.default_rng(77891).integers(len(base),size=(20000,len(base)))
        paired = (actual-full).mean(axis=1)
        hit_interval = np.quantile(paired[boot,0].mean(axis=1),[.025,.975]).tolist()
        choices[tag] = dict(accuracy=float(actual[:,:,0].mean()),cost_tokens=float(actual[:,:,1].mean()),
            accuracy_delta_vs_original=float(paired[:,0].mean()),accuracy_ci95_vs_original=hit_interval,
            relative_token_saving_vs_original=float(1-actual[:,:,1].sum()/full[:,:,1].sum()),
            new_accuracy_delta_vs_previous_gate=float(seed_delta.mean()),seed_deltas_vs_previous_gate=seed_delta.tolist(),
            incremental_token_saving=saving,
            seed_deltas_vs_original=((actual[:,:,0]-full[:,:,0]).mean(axis=0)).tolist())
    return dict(questions=len(table),states=2*len(table),triggered_states=len(changes),new_branch_times=times,
                exact_existing_boxes=sum(d['accepted_initial_box'] is not None for d in changes.values()),
                baseline_accuracy=float(full[:,:,0].mean()),baseline_tokens=float(full[:,:,1].mean()),
                comparisons=choices)


def run(mode):
    plan = verify_inputs(REG,digest(REG))
    dest = DEV if mode=='development' else TEST
    dest.mkdir(exist_ok=True)
    with (dest/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='development':
            observations = {}
            for panel in ('old400','old512'):
                collect(plan,panel,dest)
                observations[panel] = analyze(panel,dest)
            eligible = [(min(r['comparisons'][k]['incremental_token_saving'] for r in observations.values()),k)
                        for k in SLOTS if all(r['comparisons'][k]['incremental_token_saving']>0 and
                            min(r['comparisons'][k]['seed_deltas_vs_previous_gate'])>=0 for r in observations.values())]
            result = dict(selected=max(eligible)[1] if eligible else None,panels=observations)
        else:
            source = json.loads((DEV/'AUDIT.json').read_text())
            assert source['registration_sha256']==digest(REG)
            if source['selected'] is None:
                print('Development selected the established fallback. Fresh accuracy is unchanged.')
                return
            collect(plan,'fresh448',dest)
            result = analyze('fresh448',dest)
            result['selected'] = source['selected']
            result['selection_audit_sha256'] = digest(DEV/'AUDIT.json')
        result['registration_sha256'] = digest(REG)
        old.atomic(dest/'AUDIT.json',result)
        print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('register','development','confirm'))
    mode=p.parse_args().mode
    register() if mode=='register' else run(mode)
