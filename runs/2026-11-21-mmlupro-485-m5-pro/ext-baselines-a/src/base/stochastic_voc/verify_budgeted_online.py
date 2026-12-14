"""Batch the frozen semantic VERIFY comparison with exact per-path token ledgers."""

import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline,utc
from stochastic_voc.data import digest,write
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted import BATCH,CAPS,V7_SOURCES,checked_request,final_grade
from stochastic_voc.verify_budgeted_fit import OUTPUT,choose,predict
from stochastic_voc.verify_draft_bridge import IDENTITY,ORIGINAL,SOURCE_RUN,verify_inputs
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.pipeline import grade,initialize,read_jsonl
from voc_controller.state import ACTIONS,State,eligible


JOB='verify-budgeted-online-v7'
ROOT=Path('research/stochastic_voc')/JOB
SLATE=ROOT.with_name(JOB+'-slate')
FROZEN=OUTPUT/'FROZEN.json'
SEEDS=(79043,79063)
ARMS=('learned_verify','original70_greedy','fixed_stop','fixed_verify96','fixed_verify128')


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    cohort,exposure=SLATE/'cohort48.jsonl',SLATE/'EXPOSURE_AUDIT.json'
    ids=[r['id'] for r in read_jsonl(cohort)]
    assert len(ids)==len(set(ids))==48 and ids==json.loads(exposure.read_text())['ids']
    for previous in ('verify-early-online-v5','verify-shorter-online-v6'):
        earlier=ROOT.with_name(previous)/'REGISTRATION.json'
        assert not set(ids)&set(json.loads(earlier.read_text())['question_ids'])
    frozen=json.loads(FROZEN.read_text())
    assert frozen['original_sha256']==digest(ORIGINAL)
    ROOT.mkdir()
    run,spec=ROOT/'run.json',ROOT/'controller.json'
    cfg=json.loads(SOURCE_RUN.read_text())
    cfg.update(name=JOB,seeds=list(SEEDS))
    cfg['data'].update(path=f'../{SLATE.name}/{cohort.name}',limit=None)
    write(run,cfg)
    write(spec,dict(run_config=run.name,checkpoints=[256],remaining_tokens=4608,
                    step_tokens=512,repeats=1,actions=list(ACTIONS)))
    files=[cohort,exposure,run,spec,FROZEN,ORIGINAL,Path('voc_controller/actions.py'),
          *(Path('stochastic_voc')/f'{m}.py' for m in
            (*V7_SOURCES,'verify_budgeted_fit','verify_budgeted_online'))]
    reg=ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),question_ids=ids,seeds=list(SEEDS),arms=list(ARMS),
        accuracy_target=.001,token_saving_target=.50,confirmation_generated=False,
        training_questions=frozen['training_questions'],
        acquisition='Batched exact token requests. Use accuracy and generated tokens for comparison.',
        sha256={str(p):digest(p) for p in files}))
    print(digest(reg))


class NeedGeneration(BaseException):
    def __init__(self,request):
        self.request=request


class ActionReplay:
    """Run the original action code against exact, already acquired token calls."""
    def __init__(self,backend,history):
        self.backend=backend
        self.history=iter(history)

    def __getattr__(self,name):
        return getattr(self.backend,name)

    def generate(self,prefix,budget,seed,*,reasoning):
        request=(list(prefix),budget,seed,reasoning)
        entry=next(self.history,None)
        if entry is None:
            raise NeedGeneration(request)
        previous,result=entry
        if request!=previous:
            raise ValueError('Original action replay changed its model request')
        return result


def original_actions(backend,specs):
    history={key:[] for key in specs}
    results={}
    while len(results)<len(specs):
        keys,requests=[],[]
        for key,(state,action,seed,problem) in specs.items():
            if key in results:
                continue
            try:
                row=execute(ActionReplay(backend,history[key]),state,action,512,4096,seed,ACTIONS)
            except NeedGeneration as pending:
                keys.append(key)
                requests.append(pending.request)
                continue
            outcome=grade(row,problem)
            if not outcome['cost']['complete'] or outcome['status'] in (
                    'runtime_error','grading_error','unresolved_gold'):
                raise RuntimeError('Unrecoverable original action result')
            results[key]=outcome
        if requests:
            generated=backend.generate_many(requests)
            for key,request,result in zip(keys,requests,generated,strict=True):
                history[key].append((request,result))
    return results


def checkpoint(backend,batch,cap):
    prompts=[backend.prepare(p.question) for p,s in batch]
    requests=[(prompt,cap,derived_seed(seed,problem.id,'checkpoint'),True)
              for prompt,(problem,seed) in zip(prompts,batch,strict=True)]
    generated=backend.generate_many(requests)
    return [State(p.id,p.question,tuple(prompt),tuple(g.token_ids),g.text,g.finish_reason,4608,seed,g.elapsed_s)
            for prompt,g,(p,seed) in zip(prompts,generated,batch,strict=True)]


def extend(backend,states,batch,cap):
    active=[i for i,state in enumerate(states) if state.finish_reason=='length']
    requests=[(list(states[i].prompt+states[i].reasoning),cap-len(states[i].reasoning),
               derived_seed(batch[i][1],states[i].id,f'{JOB}-advance'),True) for i in active]
    result=list(states)
    for idx,gen in zip(active,backend.generate_many(requests) if requests else [],strict=True):
        old=states[idx]
        ids=old.reasoning+tuple(gen.token_ids)
        result[idx]=replace(old,reasoning=ids,text=backend.tokenizer.decode(ids,skip_special_tokens=True),
            finish_reason=gen.finish_reason,prefix_s=old.prefix_s+gen.elapsed_s)
    return result


def standard_record(raw,state,arm):
    return dict(action=arm,correct=raw['correct'],full_generated_tokens=len(state.reasoning)+raw['cost']['generated_tokens'],
        input_tokens_submitted=len(state.prompt)+raw['cost']['input_tokens_submitted'],original_action=raw['action'])


def finish_paths(backend,batch,early,refs,deadline):
    results={}
    for name,cap in CAPS.items():
        check_deadline(deadline)
        states=early if name=='STOP' else extend(backend,early,batch,cap)
        active=[i for i,state in enumerate(states) if state.finish_reason!='eos']
        requests=[checked_request(backend,states[i],
                    derived_seed(batch[i][1],states[i].id,JOB+'-'+name),name) for i in active]
        output=[dict(refs[i],action=name,original_fallback=True,full_generated_tokens=(
            refs[i]['full_generated_tokens']+len(state.reasoning)),input_tokens_submitted=(
            refs[i]['input_tokens_submitted']+len(early[i].prompt)+
            (len(early[i].prompt)+len(early[i].reasoning) if name!='STOP'
             and early[i].finish_reason=='length' else 0))) for i,state in enumerate(states)]
        generated=backend.generate_many(requests) if requests else []
        for i,request,gen in zip(active,requests,generated,strict=True):
            problem,_=batch[i]
            label,correction=final_grade(gen.text,problem.answer,problem.grader)
            state=states[i]
            inputs=len(early[i].prompt)+len(request[0])
            if name!='STOP' and early[i].finish_reason=='length':
                inputs+=len(early[i].prompt)+len(early[i].reasoning)
            output[i]=dict(action=name,correct=label.correct,full_generated_tokens=len(state.reasoning)+len(gen.token_ids),
                input_tokens_submitted=inputs,raw_answer=asdict(gen),repair=correction,state=state.to_dict())
        results[name]=output
    return results


def collect(reg,sha,out,deadline):
    plan=verify_inputs(reg,sha)
    frozen=json.loads(FROZEN.read_text())
    cfg,_,problems,backend,root,manifest=initialize(reg.with_name('controller.json'),out,JOB)
    ref=FrozenQAdapter(ORIGINAL,expected_sha256=frozen['original_sha256'])
    identity=ref.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==identity[k] for k in IDENTITY)
    assert sorted(q.id for q in problems)==sorted(plan['question_ids']) and list(cfg.seeds)==plan['seeds']
    cases=[(p,seed) for p in problems for seed in cfg.seeds]
    manifest.update(registration_sha256=sha,started_utc=utc(),completed_states=0,completed_forks=0,
        confirmation_generated=False,errors=0,timing_scope='batch acquisition, no deployment latency comparison')
    try:
        with (root/'episodes.jsonl').open('x') as episodes,(root/'records.jsonl').open('x') as records:
            for offset in range(0,len(cases),BATCH):
                check_deadline(deadline)
                batch=cases[offset:offset+BATCH]
                early=checkpoint(backend,batch,16)
                forecasts=[predict(frozen['model'],state) for state in early]
                choices=[choose(score,frozen['recipe']) for score in forecasts]
                commit=utc()
                originals=checkpoint(backend,batch,256)
                if any(state.finish_reason=='eos' for state in originals):
                    raise RuntimeError('Premature EOS in the original 256-token checkpoint')
                specs={}
                for i,((p,seed),state) in enumerate(zip(batch,originals,strict=True)):
                    act=ref.predict(state,eligible(state,512,4096))[0]
                    specs['old',i]=(state,act,derived_seed(seed,state.id,JOB+'-original'),p)
                    if choices[i]=='RESTART':
                        specs['new',i]=(early[i],'RESTART',derived_seed(seed,early[i].id,JOB+'-restart'),p)
                check_deadline(deadline)
                native=original_actions(backend,specs)
                originals_scored=[standard_record(native['old',i],state,'ORIGINAL')
                                    for i,state in enumerate(originals)]
                alternatives=finish_paths(backend,batch,early,originals_scored,deadline)
                for i,(p,seed) in enumerate(batch):
                    options={a:results[i] for a,results in alternatives.items()}
                    original=originals_scored[i]
                    options['ORIGINAL']=dict(original,original_fallback=True,full_generated_tokens=(
                        original['full_generated_tokens']+len(early[i].reasoning)),
                        input_tokens_submitted=original['input_tokens_submitted']+len(early[i].prompt))
                    if ('new',i) in native:
                        options['RESTART']=dict(standard_record(native['new',i],early[i],'RESTART'),
                                                raw_original=native['new',i])
                    decision=choices[i]
                    append(episodes,dict(problem_id=p.id,seed=seed,first=early[i].to_dict(),original=originals[i].to_dict(),
                        original_action=native['old',i],candidate=decision,options=options,committed_utc=commit,
                        gain_prediction=forecasts[i][0],token_prediction=forecasts[i][1]))
                    selected=dict(options[decision],predicted_selected_full_tokens=forecasts[i][1].get(decision))
                    arms=dict(zip(ARMS,(selected,original,options['STOP'],options['VERIFY96'],options['VERIFY128']),strict=True))
                    for arm,row in arms.items():
                        append(records,dict(problem_id=p.id,seed=seed,arm=arm,action=row['action'],correct=row['correct'],
                            full_generated_tokens=row['full_generated_tokens'],input_tokens_submitted=row['input_tokens_submitted'],
                            predicted_selected_full_tokens=row.get('predicted_selected_full_tokens')))
                    manifest['completed_states']+=1
                    manifest['completed_forks']+=len(options)
                write(root/'manifest.json',manifest)
                print(json.dumps(dict(event='semantic_review_online',states=manifest['completed_states'])),flush=True)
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
