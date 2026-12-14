"""Compare frozen selectors using paired online timed batches and independent forks."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
from time import perf_counter

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, choose, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.reference import reliability
from stochastic_voc.verify_budgeted_online import ActionReplay, NeedGeneration, checkpoint
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.evaluate import preflight
from voc_controller.pipeline import grade, initialize, read_jsonl
from voc_controller.state import eligible


JOB = 'matched-randomness-v1'
ROOT = Path('research/stochastic_voc') / JOB
SLATE = ROOT.with_name(JOB+'-slate')
PRIOR = ROOT.with_name('budget-online-v1')
CHECKPOINT = 'B4000-D24-seed42'
SEEDS = (94207, 94219)
BATCH = 8
COUNT = 128
REPEATS = 2
ARMS = ('greedy', 'reference-c2', 'softmax-c2', 'stop')
REFERENCE_ONLY = 'reference-c2-mode'
IDENTITY = ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype', 'versions',
            'context_limit', 'prefix_caching', 'enforce_eager', 'max_num_seqs')


def register():
    prior_path = PRIOR/'PROTOCOL.json'
    prior = json.loads(prior_path.read_text())
    original_receipt = json.loads((PRIOR/'REGISTRATION.json').read_text())
    assert digest(prior_path) == original_receipt['protocol_sha256']
    fit = prior['checkpoints'][CHECKPOINT]
    assert digest(fit['path']) == fit['sha256']
    policies = {r['group']:r for r in prior['recipes'] if r['checkpoint']==CHECKPOINT and
                r['group'] in (*ARMS,REFERENCE_ONLY)}
    assert set(policies) == {*ARMS,REFERENCE_ONLY} - {'stop'}
    policies['stop'] = dict(policies['greedy'],group='stop',spec={'kind':'fixed_action','action':'STOP'})
    assert policies['reference-c2']['spec']['temperature'] == policies['softmax-c2']['spec']['temperature']
    cohort, exposure = SLATE/f'cohort{COUNT}.jsonl',SLATE/'EXPOSURE_AUDIT.json'
    ids = [r['id'] for r in read_jsonl(cohort)]
    assert len(ids)==len(set(ids))==COUNT and ids==json.loads(exposure.read_text())['ids']
    assert not set(ids)&set(prior['problem_ids'])
    ROOT.mkdir(exist_ok=False)
    run, spec = ROOT/'run.json',ROOT/'controller.json'
    config = json.loads((PRIOR/'run-B4000.json').read_text())
    config.update(name=JOB,seeds=list(SEEDS))
    config['data'].update(split='test',path=f'../{SLATE.name}/{cohort.name}',limit=None)
    write(run,config)
    config = json.loads((PRIOR/'controller-B4000.json').read_text())
    config['run_config'] = run.name
    write(spec,config)
    paths = [prior_path,cohort,exposure,run,spec,Path(fit['path']),Path(__file__).resolve().relative_to(Path.cwd()),
             *(Path(d)/f for d,names in {
                 'voc_controller':('actions.py','state.py','model.py','pipeline.py','evaluate.py'),
                 'voc_baseline':('inference.py','vllm_backend.py','grading.py','grading_v2.py','config.py','data.py'),
                 'stochastic_voc':('adapter.py','budget_online.py','verify_budgeted_online.py','reference.py','policies/selection.py','matched_randomness_analysis.py'),
             }.items() for f in names)]
    plan = dict(job=JOB,created_utc=utc(),cohort=str(cohort),question_ids=ids,seeds=list(SEEDS),
        checkpoint=fit,policies=policies,batch_size=BATCH,reference_seed=SEEDS[0],reference_repeats=REPEATS,
        no_retraining=True,confirmation_generated=False,independent_evaluation_outcomes_generated=False,
        recording='Both seeds for each question batch; all action choices bound before any arm generates; randomized arm execution order. Each arm is executed separately with the same input prefix and paired seeds.',
        cost='Single exclusive GPU service, batch size eight. Measured synchronous batch processing wall seconds for common prefix, CPU eligibility/selector and selected action. Excludes initial model load, warmup, audit grading and extra reference forks. Input/output tokens counted separately.',
        matching='Expected complete batch mixture between fixed STOP and each arm, at the smallest observed mean wall cost among the three candidate arms. Cost only selects mixture weights. If no nontrivial overlap, report raw endpoints. Recompute matching per batch-cluster bootstrap draw.',
        independent_mechanism='Use two new continuation draws per eligible action on the first registered prefix seed for each question. Report greedy CONTINUE versus other multi-action states and one versus disagreeing Q heads. No test-outcome selection or policy refit.',
        stable_expansion='Require positive paired accuracy difference versus greedy and fixed Softmax at common measured cost in both seed panels, simultaneous 95% lower limits above 0 in the pooled comparison, and no material same-action output mismatch.',
        sha256={str(p):digest(p) for p in paths})
    write(ROOT/'REGISTRATION.json',plan)
    print(digest(ROOT/'REGISTRATION.json'))


def execute_batch(backend, calls, step, answer_cap, actions):
    """Replay original executor until all real requests have been serviced."""
    history = {key:[] for key in calls}
    completed = {}
    while len(completed) < len(calls):
        keys, requests = [], []
        for key,(state,action,seed) in calls.items():
            if key in completed:
                continue
            try:
                row = execute(ActionReplay(backend,history[key]),state,action,step,answer_cap,seed,actions)
            except NeedGeneration as pending:
                keys.append(key)
                requests.append(pending.request)
                continue
            if not row['cost']['complete'] or row['status']=='runtime_error':
                raise RuntimeError(f"Action failed: {row['problem_id']} {action} {row['error']}")
            completed[key] = row
        for start in range(0,len(requests),16):
            generated = backend.generate_many(requests[start:start+16])
            for key,req,gen in zip(keys[start:start+16],requests[start:start+16],generated,strict=True):
                history[key].append((req,gen))
    return completed


def grade_all(outcomes, problems, cases):
    records = []
    for key,row in outcomes.items():
        i = key if isinstance(key,int) else key[0]
        outcome = grade(row,problems[i])
        if outcome['status'] in ('grading_error','unresolved_gold'):
            raise ValueError(f"Unexpected grading status: {outcome['status']}")
        records.append(dict(outcome,index=i,repeat=None if isinstance(key,int) else key[1],
                            full_output=len(cases[i].reasoning)+outcome['cost']['generated_tokens'],
                            full_input=len(cases[i].prompt)+outcome['cost']['input_tokens_submitted']))
    return sorted(records,key=lambda r:(r['index'], r['repeat'] if r['repeat'] is not None else -1, r['action']))


def select(backend, pairs, plan, adapter, spec, config):
    started = perf_counter()
    cases = [replace(s,remaining=spec['remaining_tokens']) for s in checkpoint(backend,pairs,spec['checkpoints'][0])]
    prefix_wall = perf_counter()-started
    if any(s.finish_reason=='eos' for s in cases):
        raise ValueError('Unexpected premature checkpoint EOS under the frozen runtime')
    started = perf_counter()
    allowed = [eligible(s,spec['step_tokens'],config.answer_budget,spec['actions']) for s in cases]
    eligible_wall = perf_counter()-started
    choices, choice_wall = {}, {}
    for name in (*ARMS,REFERENCE_ONLY):
        started = perf_counter()
        choices[name] = [choose(plan['policies'][name],adapter,s,a,s.prefix_seed,JOB+'-choice')
                         for s,a in zip(cases,allowed,strict=True)]
        choice_wall[name] = perf_counter()-started
    diagnostic = [reliability(adapter.model,s,a) for s,a in zip(cases,allowed,strict=True)]
    return cases,allowed,choices,choice_wall,diagnostic,prefix_wall,eligible_wall


def collect(reg,sha,output,deadline,*,construct=initialize,runtime_fields=IDENTITY):
    plan = verify_inputs(reg,sha)
    assert plan['job']==JOB and plan['no_retraining'] and not plan['confirmation_generated']
    fit=plan['checkpoint']
    adapter=FrozenQAdapter(fit['path'],expected_sha256=fit['sha256'])
    config,spec,problems,backend,dest,manifest = construct(reg.with_name('controller.json'),output,JOB,
        preflight=lambda c,s,p:preflight(adapter.model,c,s,p))
    source = adapter.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==source[k] for k in runtime_fields)
    assert {p.id for p in problems}==set(plan['question_ids']) and list(config.seeds)==plan['seeds']
    assert backend.metadata['backend']==plan.get('runtime', 'vllm')
    assert plan['batch_size']==BATCH and plan['reference_repeats']==REPEATS
    bank={p.id:p for p in problems}
    ordered=[bank[q] for q in plan['question_ids']]
    stats=dict(manifest,status='running',registration_sha256=sha,completed_states=0,completed_forks=0,
               completed_batches=0,reference_forks=0,errors=0,confirmation_generated=False)
    write(dest/'manifest.json',stats)
    try:
        warm=backend.prepare('What is the sum of two and three?')
        backend.generate_many([(warm,32,44131+i,True) for i in range(BATCH)])
        with (dest/'commitments.jsonl').open('x') as commits,(dest/'batches.jsonl').open('x') as results:
            for offset in range(0,len(ordered),BATCH):
                group = offset//BATCH
                questions=ordered[offset:offset+BATCH]
                for seed in config.seeds:
                    check_deadline(deadline)
                    pairs=[(p,seed) for p in questions]
                    cases,allowed,choices,choice_wall,diagnostic,prefix_wall,eligible_wall = select(
                        backend,pairs,plan,adapter,spec,config)
                    order=list(ARMS)
                    random.Random(derived_seed(seed,str(group),JOB+'-arm-order')).shuffle(order)
                    base_seeds=[derived_seed(seed,s.id,JOB+'-online-generation') for s in cases]
                    ref_seeds=[[derived_seed(seed,s.id,f'{JOB}-reference-{rep}') for rep in range(REPEATS)]
                               for s in cases] if seed==plan['reference_seed'] else []
                    assert all(len({base,*ref})==REPEATS+1 for base,ref in zip(base_seeds,ref_seeds))
                    append(commits,dict(group=group,seed=seed,states=[s.to_dict() for s in cases],
                        allowed=allowed,choices=choices,diagnostic=diagnostic,online_seeds=base_seeds,
                        reference_seeds=ref_seeds,order=order,committed_utc=utc()))
                    arms={}
                    for name in order:
                        calls={i:(s,choices[name][i]['action'],base_seeds[i]) for i,s in enumerate(cases)}
                        start=perf_counter()
                        raw=execute_batch(backend,calls,spec['step_tokens'],config.answer_budget,spec['actions'])
                        wall=perf_counter()-start
                        graded=grade_all(raw,questions,cases)
                        arms[name]=dict(selected=graded,run_wall_s=wall,choice_wall_s=choice_wall[name],
                            total_wall_s=prefix_wall+eligible_wall+choice_wall[name]+wall)
                        stats['completed_forks']+=len(graded)
                    references=[]
                    for rep in range(REPEATS if ref_seeds else 0):
                        for action in spec['actions']:
                            calls={(i,rep,action):(s,action,ref_seeds[i][rep]) for i,s in enumerate(cases)
                                   if action in allowed[i]}
                            raw=execute_batch(backend,calls,spec['step_tokens'],config.answer_budget,spec['actions'])
                            references.extend(grade_all(raw,questions,cases))
                    append(results,dict(group=group,seed=seed,prefix_wall_s=prefix_wall,eligibility_wall_s=eligible_wall,
                                        arms=arms,reference=references,finished_utc=utc()))
                    stats['reference_forks']+=len(references)
                    stats['completed_states']+=len(cases)
                    stats['completed_batches']+=1
                    write(dest/'manifest.json',stats)
                    print(json.dumps(dict(event='matched_batch',states=stats['completed_states'],
                                          online=stats['completed_forks'],reference=stats['reference_forks'])),flush=True)
        stats['status']='complete'
    except BaseException as exc:
        stats.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stats['finished_utc']=utc()
        write(dest/'manifest.json',stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    options=parser.parse_args()
    if options.register:
        register()
    else:
        collect(options.registration,options.sha256,options.output,options.deadline)
