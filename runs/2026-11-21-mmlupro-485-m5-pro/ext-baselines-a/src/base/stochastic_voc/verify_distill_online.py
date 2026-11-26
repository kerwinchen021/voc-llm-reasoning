"""Evaluate the frozen short-solver adapter, conditional VERIFY and RESTART."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_budgeted import effect
from stochastic_voc.budget_online import check_deadline,utc
from stochastic_voc.data import digest,write
from stochastic_voc.online import append
from stochastic_voc.verify_arithmetic_repair import repair
from stochastic_voc.verify_budgeted import BATCH,V7_SOURCES
from stochastic_voc.verify_budgeted_online import checkpoint,original_actions,standard_record
from stochastic_voc.verify_distill import RANK,standard_prompt,verify_prompt
from stochastic_voc.verify_draft_bridge import IDENTITY,ORIGINAL,SOURCE_RUN,verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade,initialize,read_jsonl,settings
from voc_controller.state import State,eligible


JOB='verify-distill-online-v9'
ROOT=Path('research/stochastic_voc')/JOB
SLATE=ROOT.with_name(JOB+'-slate')
TRAIN=(Path('outputs/stochastic-verify-distill-train-v9-shared-61324302/retrieved/')
       /'outputs/stochastic-verify-distill-train-v9')
TRAIN_EXAMPLES=Path('research/stochastic_voc/verify-distill-train-v9/examples.jsonl')
SEEDS=(82031,82061)
ARMS=('conditional_verify','original70_greedy','adapter_stop','always_verify')
LIMIT=256


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    cohort,exposure=SLATE/'cohort64.jsonl',SLATE/'EXPOSURE_AUDIT.json'
    ids=[r['id'] for r in read_jsonl(cohort)]
    assert len(ids)==len(set(ids))==64 and ids==json.loads(exposure.read_text())['ids']
    assert not set(ids)&{r['problem_id'] for r in read_jsonl(TRAIN_EXAMPLES)}
    for earlier in ('verify-early-online-v5','verify-shorter-online-v6','verify-numeric-online-v8'):
        old=json.loads((ROOT.with_name(earlier)/'REGISTRATION.json').read_text())
        assert not set(ids)&set(old['question_ids'])
    metrics=json.loads((TRAIN/'manifest.json').read_text())
    assert metrics['status']=='complete' and metrics['training_only'] and not metrics['confirmation_generated']
    weights={TRAIN/'adapter'/file:sha for file,sha in metrics['adapter_sha256'].items()}
    assert all(digest(p)==sha for p,sha in weights.items())
    ROOT.mkdir()
    run,spec=ROOT/'run.json',ROOT/'controller.json'
    cfg=json.loads(SOURCE_RUN.read_text())
    cfg.update(name=JOB,seeds=list(SEEDS))
    cfg['data'].update(path=f'../{SLATE.name}/{cohort.name}',limit=None)
    write(run,cfg)
    write(spec,dict(run_config=run.name,checkpoints=[256],remaining_tokens=4608,step_tokens=512,
                    repeats=1,actions=['STOP','CONTINUE','VERIFY','RESTART']))
    required=[cohort,exposure,run,spec,ORIGINAL,TRAIN/'manifest.json',*weights,Path('voc_controller/actions.py'),
        *(Path('stochastic_voc')/f'{name}.py' for name in (*V7_SOURCES,'verify_budgeted_online',
           'verify_budgeted_fit','analyze_verify_early','analyze_verify_budgeted','verify_distill','verify_distill_online'))]
    reg=ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),question_ids=ids,seeds=list(SEEDS),arms=list(ARMS),
        adapter_location=str(TRAIN/'adapter'),training_manifest_sha256=digest(TRAIN/'manifest.json'),
        new_training_data_read_by_online=False,confirmation_generated=False,generated_cap=LIMIT,
        accuracy_target=.001,output_saving_target=.50,
        rule='Review when output is invalid or a false equality matches the final answer. Restart independently if the review remains invalid.',
        sha256={str(p):digest(p) for p in required}))
    print(digest(reg))


@contextmanager
def with_lora_support():
    import vllm

    native=vllm.LLM
    vllm.LLM=lambda *args,**kwargs:native(*args,enable_lora=True,max_lora_rank=RANK,max_loras=1,**kwargs)
    try:
        yield
    finally:
        vllm.LLM=native


@contextmanager
def use_adapter(backend,lora):
    native=backend.engine.generate
    backend.engine.generate=lambda *args,**kwargs:native(*args,lora_request=lora,**kwargs)
    try:
        yield
    finally:
        backend.engine.generate=native


def valid(text):
    return grade_answer(text,'0','numeric_v2').status=='ok'


def requires_review(text):
    return not valid(text) or repair(text) is not None


def run_branch(backend,batch,indices,stage,drafts=None):
    requests=[]
    for i in indices:
        p,seed=batch[i]
        prompt=standard_prompt(p.question)
        if stage=='VERIFY':
            prompt=verify_prompt(p.question,drafts[i]['text'])
        elif stage=='RESTART':
            prompt+='\nSolve again using a fresh independent calculation.'
        ids=backend.prepare_control(prompt)
        requests.append((ids,LIMIT,derived_seed(seed,p.id,f'{JOB}-{stage}'),False))
    generated=backend.generate_many(requests) if requests else []
    return {i:dict(asdict(item),input_tokens=len(call[0]),seed=call[2])
            for i,call,item in zip(indices,requests,generated,strict=True)}


def deployment(p,draft,review,restart,ref,check):
    action='STOP'
    observations=[draft]
    if check:
        action='VERIFY'
        observations.append(review)
        if not valid(review['text']):
            action='RESTART'
            observations.append(restart)
    last=observations[-1]['text']
    extra=action=='RESTART' and not valid(last)
    correct=ref['correct'] if extra else grade_answer(last,p.answer,p.grader).correct
    return dict(action=action,correct=correct,added_original_fallback=extra,
        full_generated_tokens=sum(len(x['token_ids']) for x in observations)+(ref['full_generated_tokens'] if extra else 0),
        input_tokens_submitted=sum(x['input_tokens'] for x in observations)+(ref['input_tokens_submitted'] if extra else 0))


def collect(reg,sha,out,deadline):
    from vllm.lora.request import LoRARequest

    plan=verify_inputs(reg,sha)
    assert plan['generated_cap']==LIMIT
    with with_lora_support():
        cfg,_,problems,backend,root,manifest=initialize(reg.with_name('controller.json'),out,JOB)
    original=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    source=original.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==source[k] for k in IDENTITY)
    assert sorted(p.id for p in problems)==sorted(plan['question_ids']) and list(cfg.seeds)==plan['seeds']
    lora=LoRARequest('arithmetic-review',1,str(Path(plan['adapter_location']).resolve()))
    tasks=[(p,s) for p in problems for s in cfg.seeds]
    manifest.update(status='running',registration_sha256=sha,started_utc=utc(),completed_states=0,
        completed_forks=0,errors=0,confirmation_generated=False,timing_scope='Batched tokens and correctness.')
    write(root/'manifest.json',manifest)
    try:
        with (root/'episodes.jsonl').open('x') as episodes,(root/'records.jsonl').open('x') as records:
            for offset in range(0,len(tasks),BATCH):
                check_deadline(deadline)
                batch=tasks[offset:offset+BATCH]
                states=checkpoint(backend,batch,256)
                if any(state.finish_reason=='eos' for state in states):
                    raise RuntimeError('Premature EOS in the original checkpoint')
                specs={}
                for i,((p,seed),state) in enumerate(zip(batch,states,strict=True)):
                    action=original.predict(state,eligible(state,512,4096))[0]
                    specs[i]=(state,action,derived_seed(seed,state.id,JOB+'-original'),p)
                native=original_actions(backend,specs)
                children=range(len(batch))
                with use_adapter(backend,lora):
                    drafts=run_branch(backend,batch,children,'DRAFT')
                    flagged=[requires_review(drafts[i]['text']) for i in children]
                    commit=utc()
                    reviews=run_branch(backend,batch,children,'VERIFY',drafts)
                    stalled=[i for i,r in reviews.items() if not valid(r['text'])]
                    restarted=run_branch(backend,batch,stalled,'RESTART')
                for i,(p,seed) in enumerate(batch):
                    original_row=standard_record(native[i],states[i],'ORIGINAL')
                    draft,review,second=drafts[i],reviews[i],restarted.get(i)
                    treatments=(deployment(p,draft,review,second,original_row,flagged[i]),original_row,
                        deployment(p,draft,review,second,original_row,False),
                        deployment(p,draft,review,second,original_row,True))
                    append(episodes,dict(problem_id=p.id,seed=seed,original_state=states[i].to_dict(),original=native[i],
                        draft=draft,review=review,restart=second,flagged=flagged[i],committed_utc=commit))
                    for arm,summary in zip(ARMS,treatments,strict=True):
                        append(records,dict(summary,arm=arm,problem_id=p.id,seed=seed))
                    manifest['completed_states']+=1
                    manifest['completed_forks']+=3+int(i in restarted)
                write(root/'manifest.json',manifest)
                print(json.dumps(dict(event='distilled_solver_eval',states=manifest['completed_states'])),flush=True)
        manifest['status']='complete'
    except BaseException as exc:
        manifest.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc']=utc()
        write(root/'manifest.json',manifest)


def audit(root,destination):
    reg=ROOT/'REGISTRATION.json'
    plan=verify_inputs(reg,digest(reg))
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['status']=='complete' and not manifest['errors'] and not manifest['fixture_only']
    assert manifest['registration_sha256']==digest(reg) and not manifest['confirmation_generated']
    config,_=settings(ROOT/'controller.json')
    bank={r.id:r for r in load_problems(config.data)[0]}
    adapter=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    episodes=read_jsonl(root/'episodes.jsonl')
    rows=read_jsonl(root/'records.jsonl')
    by_key={(r['problem_id'],r['seed'],r['arm']):r for r in rows}
    expected={(q,s) for q in plan['question_ids'] for s in plan['seeds']}
    assert len(episodes)==len(expected)==manifest['completed_states']
    assert {(r['problem_id'],r['seed']) for r in episodes}==expected
    assert len(by_key)==len(rows)==len(expected)*len(ARMS)
    arms={a:[] for a in ARMS}
    changes=Counter()
    for item in episodes:
        pid,seed=item['problem_id'],item['seed']
        p=bank[pid]
        state=State.from_dict(item['original_state'])
        assert state.problem_id==pid and state.prefix_seed==seed
        raw=item['original']
        assert raw['state_id']==state.id and adapter.predict(state,eligible(state,512,4096))[0]==raw['action']
        assert grade(dict(raw),p)['correct']==raw['correct']
        ref=standard_record(raw,state,'ORIGINAL')
        draft,review,restart=(item[k] for k in ('draft','review','restart'))
        assert requires_review(draft['text'])==item['flagged']
        assert (not valid(review['text']))==(restart is not None)
        assert all(len(r['token_ids'])<=LIMIT for r in (draft,review,restart) if r is not None)
        grouped=(deployment(p,draft,review,restart,ref,item['flagged']),ref,
                 deployment(p,draft,review,restart,ref,False),deployment(p,draft,review,restart,ref,True))
        conditional,_,direct,always=grouped
        if item['flagged']:
            changes.update(flagged=1,rescued=int(conditional['correct'] and not direct['correct']),
                harmed=int(direct['correct'] and not conditional['correct']))
        else:
            changes.update(unflagged=1,hypothetical_rescue=int(always['correct'] and not direct['correct']),
                hypothetical_harm=int(direct['correct'] and not always['correct']))
        for name,metrics in zip(ARMS,grouped,strict=True):
            saved=by_key[pid,seed,name]
            for key,value in metrics.items():
                assert saved[key]==value
            arms[name].append(saved)
    candidate,reference=arms['conditional_verify'],arms['original70_greedy']
    primary=effect(candidate,reference)
    write(destination,dict(status='audited',model=manifest['model']['model_id'],questions=len(bank),
        paired_states=len(expected),primary=primary,conditional_review=dict(changes),reserved_used=False,
        arms={name:dict(correct=sum(r['correct'] for r in rws),accuracy=float(np.mean([r['correct'] for r in rws])),
             output=float(np.mean([r['full_generated_tokens'] for r in rws])),
             choices=dict(Counter(r['action'] for r in rws))) for name,rws in arms.items()},
        per_seed={str(s):effect([r for r in candidate if r['seed']==s],[r for r in reference if r['seed']==s])
                  for s in plan['seeds']},
        timing_scope=manifest['timing_scope'],
        hashes={k:digest(root/k) for k in ('manifest.json','episodes.jsonl','records.jsonl')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args()
    if args.register:
        register()
    elif args.audit:
        audit(args.audit,args.output)
    else:
        collect(args.registration,args.sha256,args.output,args.deadline)
