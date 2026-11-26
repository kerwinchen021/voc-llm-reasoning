"""Freeze and test the earlier native VERIFY scheduler on paired new questions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import write
from stochastic_voc.online import append, deployment_record
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, verify_inputs
from stochastic_voc.verify_draft_online import legacy, register
from stochastic_voc.verify_early import final_request
from stochastic_voc.verify_early_fit import OUTPUT, choose, estimate
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.pipeline import grade, initialize
from voc_controller.state import ACTIONS, State, verification


JOB = 'verify-early-online-v5'
ROOT = Path('research/stochastic_voc')/JOB
FROZEN = OUTPUT/'FROZEN.json'
ARMS = ('early_gate', 'original70_greedy', 'fixed_verify', 'fixed_early_stop')
SOURCE = [Path('stochastic_voc')/f'{m}.py' for m in ('verify_early','verify_early_fit','verify_early_online')]


def first_checkpoint(backend, problem, seed):
    start = time.perf_counter()
    prompt = backend.prepare(problem.question)
    gen = backend.generate(prompt,32,derived_seed(seed,problem.id,'checkpoint'),reasoning=True)
    return State(problem.id,problem.question,tuple(prompt),tuple(gen.token_ids),gen.text,
                 gen.finish_reason,4608,seed,gen.elapsed_s,time.perf_counter()-start)


def advance(backend, early, seed):
    if early.finish_reason != 'length':
        return early
    start = time.perf_counter()
    gen = backend.generate(list(early.prompt+early.reasoning),96,seed,reasoning=True)
    ids = early.reasoning+tuple(gen.token_ids)
    text = backend.tokenizer.decode(ids,skip_special_tokens=True)
    return replace(early,reasoning=ids,text=text,finish_reason=gen.finish_reason,
                   prefix_s=early.prefix_s+gen.elapsed_s,prefix_wall_s=early.prefix_wall_s+time.perf_counter()-start)


def arithmetic_claim(state,variant):
    if not variant.startswith('VERIFY'):
        return None
    check=verification(state.text)
    return None if check and variant=='VERIFY_BAD' and check['valid'] else check


def terminal(backend,state,variant,seed,problem,advance_paid):
    start=time.perf_counter()
    claim=arithmetic_claim(state,variant)
    ids,cap,new_seed,thinking=final_request(backend,state,seed,claim)
    answer=backend.generate(ids,cap,new_seed,reasoning=thinking)
    elapsed=state.prefix_wall_s+time.perf_counter()-start
    result=grade_answer(answer.text,problem.answer,problem.grader)
    return dict(action=variant,actual_verify=claim is not None,claim=claim,terminal_text=answer.text,
        terminal_token_ids=answer.token_ids,
        correct=result.correct,status=result.status,cost_complete=True,inference_calls=2+int(advance_paid),
        tool_calls=int(claim is not None),controller_s=0.,full_generated_tokens=len(state.reasoning)+len(answer.token_ids),
        input_tokens_submitted=len(state.prompt)+len(ids)+(
            len(state.prompt)+32 if advance_paid else 0),
        fresh_latency_component_sum_s=elapsed)


def fallback(original,early,variant,advance_paid=False):
    return dict(original,action=variant,actual_verify=False,original_fallback=True,
        full_generated_tokens=original['full_generated_tokens']+len(early.reasoning),
        input_tokens_submitted=original['input_tokens_submitted']+len(early.prompt)+(
            len(early.prompt)+32 if advance_paid else 0),
        inference_calls=original['inference_calls']+1+int(advance_paid),
        fresh_latency_component_sum_s=original['fresh_latency_component_sum_s']+early.prefix_wall_s)


def collect(reg,sha,out,deadline):
    plan=verify_inputs(reg,sha)
    frozen=json.loads(FROZEN.read_text())
    adapter=FrozenQAdapter(ORIGINAL,expected_sha256=frozen['original_sha256'])
    config,_,problems,backend,root,manifest=initialize(reg.with_name('controller.json'),out,JOB)
    model=adapter.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==model[k] for k in IDENTITY)
    assert sorted(p.id for p in problems)==sorted(plan['question_ids']) and list(config.seeds)==plan['seeds']
    manifest.update(registration_sha256=sha,started_utc=utc(),completed_states=0,completed_forks=0,
                    errors=0,confirmation_generated=False)
    write(root/'manifest.json',manifest)
    try:
        with (root/'episodes.jsonl').open('x') as episodes, (root/'records.jsonl').open('x') as records:
            for problem in problems:
                for seed in config.seeds:
                    check_deadline(deadline)
                    early=first_checkpoint(backend,problem,seed)
                    start=time.perf_counter()
                    forecast=estimate(frozen['model'],early)
                    selected=choose(forecast,frozen['recipe'])
                    route_time=time.perf_counter()-start
                    choices=dict(early_gate=selected,fixed_verify='VERIFY',fixed_early_stop='STOP')
                    commit=utc()
                    reference,original_state,original_outcome=legacy(backend,adapter,problem,seed,JOB)
                    progressed=advance(backend,early,derived_seed(seed,early.id,JOB+'-advance'))
                    pathways={}
                    for route in dict.fromkeys(choices.values()):
                        check_deadline(deadline)
                        if route=='ORIGINAL':
                            case=fallback(reference,early,route)
                        elif route=='RESTART':
                            result=grade(execute(backend,early,route,512,4096,
                                derived_seed(seed,early.id,JOB+'-restart'),ACTIONS),problem)
                            if not result['cost']['complete']:
                                raise RuntimeError('Incomplete RESTART')
                            case=deployment_record(dict(action=route,controller_s=0.),result,early,seed,0.,'gsm8k')
                            case['raw_restart']=result
                        else:
                            state=early if route=='STOP' else progressed
                            advanced=route!='STOP' and early.finish_reason=='length'
                            if state.finish_reason=='eos':
                                case=fallback(reference,state,route,advanced)
                            else:
                                actual_route='VERIFY' if arithmetic_claim(state,route) else 'ordinary'
                                case=terminal(backend,state,route,derived_seed(seed,state.id,JOB+'-'+actual_route),
                                              problem,advanced)
                        pathways[route]=case
                    append(episodes,dict(problem_id=problem.id,prefix_seed=seed,early=early.to_dict(),advanced=progressed.to_dict(),
                        original_state=original_state.to_dict(),original_outcome=original_outcome,choices=choices,
                        gain_prediction=forecast[0],token_prediction=forecast[1],committed_utc=commit,pathways=pathways))
                    append(records,reference)
                    for arm,route in choices.items():
                        cost=route_time if arm=='early_gate' else 0.
                        path=pathways[route]
                        if not path['cost_complete'] or path['status'] in ('grading_error','unresolved_gold','runtime_error'):
                            raise RuntimeError('Incomplete native draft route')
                        append(records,dict(path,arm=arm,problem_id=problem.id,policy_seed=seed,prefix_seed=seed,
                            controller_s=path['controller_s']+cost,
                            fresh_latency_component_sum_s=path['fresh_latency_component_sum_s']+cost,
                            predicted_selected_full_tokens=forecast[1].get(route,forecast[1]['ORIGINAL'])))
                    manifest['completed_states']+=1
                    manifest['completed_forks']+=len(pathways)+1
                    write(root/'manifest.json',manifest)
                    print(json.dumps(dict(event='early_state_complete',states=manifest['completed_states'])),flush=True)
        manifest['status']='complete'
    except BaseException as exc:
        manifest.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc']=utc()
        write(root/'manifest.json',manifest)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    if args.register:
        register(JOB,ROOT,FROZEN,SOURCE,arms=ARMS,
                 primary='Paired native-checkpoint gate vs original70 greedy. Accuracy gain at least 0.001.')
    else:
        collect(args.registration,args.sha256,args.output,args.deadline)
