"""Paired online comparison of the frozen shorter-native-checkpoint gate."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append, deployment_record
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from stochastic_voc.verify_draft_online import legacy
from stochastic_voc.verify_early import final_request
from stochastic_voc.verify_early_online import ARMS, arithmetic_claim
from stochastic_voc.verify_shorter_fit import OUTPUT, choose, estimate
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.pipeline import grade, initialize, read_jsonl
from voc_controller.state import ACTIONS, State


JOB = 'verify-shorter-online-v6'
ROOT = Path('research/stochastic_voc')/JOB
SLATE = ROOT.with_name(JOB+'-slate')
FROZEN = OUTPUT/'FROZEN.json'
SEEDS = (77041,77053)


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    cohort, exposure = SLATE/'cohort64.jsonl', SLATE/'EXPOSURE_AUDIT.json'
    ids=[r['id'] for r in read_jsonl(cohort)]
    assert ids==json.loads(exposure.read_text())['ids'] and len(set(ids))==len(ids)==64
    previous=ROOT.with_name('verify-early-online-v5')/'REGISTRATION.json'
    assert not set(ids)&set(json.loads(previous.read_text())['question_ids'])
    frozen=json.loads(FROZEN.read_text())
    assert frozen['original_sha256']==digest(ORIGINAL)
    ROOT.mkdir()
    run, spec=ROOT/'run.json',ROOT/'controller.json'
    config=json.loads(SOURCE_RUN.read_text())
    config.update(name=JOB,seeds=list(SEEDS))
    config['data'].update(path=f'../{SLATE.name}/{cohort.name}',limit=None)
    write(run,config)
    write(spec,dict(run_config=run.name,checkpoints=[256],remaining_tokens=4608,step_tokens=512,
                    repeats=1,actions=list(ACTIONS)))
    files=[cohort,exposure,run,spec,FROZEN,ORIGINAL,Path('voc_controller/actions.py'),
           *(Path('stochastic_voc')/f'{name}.py' for name in (
               'verify_gate','verify_gate_bridge','verify_gate_fit','verify_draft','verify_draft_bridge',
               'verify_draft_fit','verify_draft_online','verify_early','verify_early_fit','verify_early_online',
               'verify_shorter','verify_shorter_fit','verify_shorter_online'))]
    path=ROOT/'REGISTRATION.json'
    write(path,dict(job=JOB,created_utc=utc(),question_ids=ids,seeds=list(SEEDS),arms=list(ARMS),
        initial_cap=frozen['initial_cap'],reference_v5_registration_sha256=digest(previous),
        accuracy_target=.001,generated_token_saving_target=.5,confirmation_generated=False,
        verifier_substudy='On every eligible 128-token state, pair ordinary and arithmetic-feedback finalization with the same seed.',
        sha256={str(p):digest(p) for p in files}))
    print(digest(path))


def first_state(backend,problem,seed,cap):
    start=time.perf_counter()
    prompt=tuple(backend.prepare(problem.question))
    if cap:
        initial=backend.generate(list(prompt),cap,derived_seed(seed,problem.id,'checkpoint'),reasoning=True)
        ids,text,end,elapsed=tuple(initial.token_ids),initial.text,initial.finish_reason,initial.elapsed_s
    else:
        ids,text,end,elapsed=(),'','length',0.
    return State(problem.id,problem.question,prompt,ids,text,end,4608,seed,elapsed,time.perf_counter()-start)


def advance(backend,state,seed):
    if state.finish_reason!='length':
        return state
    start=time.perf_counter()
    result=backend.generate(list(state.prompt+state.reasoning),128-len(state.reasoning),seed,reasoning=True)
    ids=state.reasoning+tuple(result.token_ids)
    return replace(state,reasoning=ids,text=backend.tokenizer.decode(ids,skip_special_tokens=True),
        finish_reason=result.finish_reason,prefix_s=state.prefix_s+result.elapsed_s,
        prefix_wall_s=state.prefix_wall_s+time.perf_counter()-start)


def path(backend,first,second,reference,problem,seed,variant,cap,finalization):
    state=first if variant in ('STOP','RESTART','ORIGINAL') else second
    advanced=variant not in ('STOP','RESTART','ORIGINAL') and first.finish_reason=='length'
    prefix_calls=int(bool(cap))+int(advanced)
    prefix_input=(len(first.prompt) if cap else 0)+(len(first.prompt)+len(first.reasoning) if advanced else 0)
    if variant=='ORIGINAL' or state.finish_reason=='eos':
        return dict(reference,action=variant,actual_verify=False,original_fallback=True,
            full_generated_tokens=reference['full_generated_tokens']+len(state.reasoning),
            input_tokens_submitted=reference['input_tokens_submitted']+prefix_input,
            inference_calls=reference['inference_calls']+prefix_calls,
            fresh_latency_component_sum_s=reference['fresh_latency_component_sum_s']+state.prefix_wall_s)
    if variant=='RESTART':
        raw=grade(execute(backend,first,'RESTART',512,4096,derived_seed(seed,first.id,JOB+'-restart'),ACTIONS),problem)
        row=deployment_record(dict(action='RESTART',controller_s=0.),raw,first,seed,0.,'gsm8k')
        return dict(row,raw_restart=raw,inference_calls=prefix_calls+raw['cost']['inference_calls'],
                    input_tokens_submitted=prefix_input+raw['cost']['input_tokens_submitted'])
    tick=time.perf_counter()
    claim=arithmetic_claim(state,variant)
    cache_key=(state.id,claim is not None)
    if cache_key not in finalization:
        match_seed=derived_seed(seed,state.id,JOB+'-finalize')
        request,limit,call_seed,reasoning=final_request(backend,state,match_seed,claim)
        answer=backend.generate(request,limit,call_seed,reasoning=reasoning)
        checked=grade_answer(answer.text,problem.answer,problem.grader)
        finalization[cache_key]=dict(actual_verify=claim is not None,claim=claim,terminal_text=answer.text,
            terminal_token_ids=answer.token_ids,terminal_seed=call_seed,
            correct=checked.correct,status=checked.status,cost_complete=True,
            inference_calls=prefix_calls+1,tool_calls=int(claim is not None),controller_s=0.,
            full_generated_tokens=len(state.reasoning)+len(answer.token_ids),
            input_tokens_submitted=prefix_input+len(request),
            fresh_latency_component_sum_s=state.prefix_wall_s+time.perf_counter()-tick)
    return dict(finalization[cache_key],action=variant)


def collect(reg,sha,out,deadline):
    plan=verify_inputs(reg,sha)
    frozen=json.loads(FROZEN.read_text())
    cap=frozen['initial_cap']
    assert cap==plan['initial_cap'] and cap in (0,8,16)
    adapter=FrozenQAdapter(ORIGINAL,expected_sha256=frozen['original_sha256'])
    cfg,_,problems,backend,root,manifest=initialize(reg.with_name('controller.json'),out,JOB)
    original=adapter.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==original[k] for k in IDENTITY)
    assert sorted(p.id for p in problems)==sorted(plan['question_ids']) and list(cfg.seeds)==plan['seeds']
    manifest.update(registration_sha256=sha,started_utc=utc(),initial_cap=cap,
        completed_states=0,completed_forks=0,verifier_substudy_states=0,errors=0,confirmation_generated=False)
    write(root/'manifest.json',manifest)
    try:
        with (root/'episodes.jsonl').open('x') as episodes, (root/'records.jsonl').open('x') as records:
            for problem in problems:
                for seed in cfg.seeds:
                    check_deadline(deadline)
                    early=first_state(backend,problem,seed,cap)
                    start=time.perf_counter()
                    forecasts=estimate(frozen['model'],early)
                    choice=choose(forecasts,frozen['recipe'])
                    decision_s=time.perf_counter()-start
                    choices=dict(early_gate=choice,fixed_verify='VERIFY',fixed_early_stop='STOP')
                    commit=utc()
                    reference,original_state,raw=legacy(backend,adapter,problem,seed,JOB)
                    second=advance(backend,early,derived_seed(seed,early.id,JOB+'-advance'))
                    paths,cache={},{}
                    for name in dict.fromkeys(choices.values()):
                        check_deadline(deadline)
                        paths[name]=path(backend,early,second,reference,problem,seed,name,cap,cache)
                    comparison=None
                    if paths['VERIFY'].get('actual_verify'):
                        check_deadline(deadline)
                        comparison=paths.get('CONTINUE') or path(
                            backend,early,second,reference,problem,seed,'CONTINUE',cap,cache)
                        manifest['verifier_substudy_states']+=1
                    append(episodes,dict(problem_id=problem.id,prefix_seed=seed,early=early.to_dict(),advanced=second.to_dict(),
                        original_state=original_state.to_dict(),original_outcome=raw,choices=choices,committed_utc=commit,
                        gain_prediction=forecasts[0],token_prediction=forecasts[1],pathways=paths,
                        arithmetic_no_feedback=comparison))
                    append(records,reference)
                    for arm,name in choices.items():
                        result=paths[name]
                        if not result['cost_complete'] or result['status'] in ('runtime_error','grading_error','unresolved_gold'):
                            raise RuntimeError('Incomplete selected program')
                        overhead=decision_s if arm=='early_gate' else 0.
                        append(records,dict(result,arm=arm,problem_id=problem.id,policy_seed=seed,prefix_seed=seed,
                            controller_s=result['controller_s']+overhead,
                            fresh_latency_component_sum_s=result['fresh_latency_component_sum_s']+overhead,
                            predicted_selected_full_tokens=forecasts[1].get(name,forecasts[1]['ORIGINAL'])))
                    manifest['completed_states']+=1
                    manifest['completed_forks']+=len(paths)+1+int(comparison is not None and 'CONTINUE' not in paths)
                    write(root/'manifest.json',manifest)
                    print(json.dumps(dict(event='shorter_gate_state',states=manifest['completed_states'])),flush=True)
        manifest['status']='complete'
    except BaseException as exc:
        manifest.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc']=utc()
        write(root/'manifest.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    if args.register:
        register()
    else:
        collect(args.registration,args.sha256,args.output,args.deadline)
