"""Prospective exact arithmetic verification of a frozen native low-temperature solver."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_budgeted import effect
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted import BATCH, V7_SOURCES
from stochastic_voc.verify_budgeted_online import checkpoint, original_actions, standard_record
from stochastic_voc.verify_concise_transfer import JOB as DEVELOPMENT_JOB, ROOT as DEVELOPMENT, SLATE
from stochastic_voc.verify_distill_online import valid
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from stochastic_voc.verify_finalize_online import finalizations, restart_checkpoints
from stochastic_voc.verify_trace_arithmetic import check_terminal
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade, initialize, read_jsonl, settings
from voc_controller.state import ACTIONS, State, eligible


JOB = 'verify-proof-online-v16'
ROOT = Path('research/stochastic_voc') / JOB
SEEDS = (88169, 88177)
ARMS = ('proof_with_restart','original70_greedy','base64_t20','proof_without_restart')
TEMPERATURE = .20
REASON_CAP = 64
ANSWER_CAP = 4096


def features(question):
    text=question.lower()
    digits=re.findall(r'(?<!\w)\d+(?:\.\d+)?',text)
    cues=((' each ',' per ',' every '),(' more ',' less ',' fewer ',' left '),
          (' total',' altogether',' in all'),('groups','times','multiples'))
    return [np.log1p(len(text)),len(digits),np.log1p(sum(len(v) for v in digits)),
            *(float(any(word in text for word in group)) for group in cues)]


def fit_cost(source,bank):
    rows=read_jsonl(source/'episodes.jsonl')
    x=np.array([features(bank[r['problem_id']]['question']) for r in rows])
    y=np.array([r['answers'][2]['generated_tokens'] for r in rows],dtype=float)
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale<1e-8]=1.
    z=(x-center)/scale
    bias=float(y.mean())
    beta=np.linalg.solve(z.T@z+12*np.eye(z.shape[1]),z.T@(y-bias))
    return dict(mean=center.tolist(),scale=scale.tolist(),bias=bias,weights=beta.tolist(),
                training_pairs=len(rows),ridge=12)


def predicted(question,model):
    attrs=np.array(features(question))
    standardized=(attrs-model['mean'])/model['scale']
    return float(np.clip(model['bias']+standardized@model['weights'],1,ANSWER_CAP))


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    source=Path(f'outputs/stochastic-{DEVELOPMENT_JOB}-shared-61324302')
    audits=json.loads((source/'AUDIT.json').read_text())
    episodes=source/'retrieved'/'outputs'/f'stochastic-{DEVELOPMENT_JOB}'
    assert all(digest(episodes/path)==sha for path,sha in audits['hashes'].items())
    known={row['id']:row for row in read_jsonl(DEVELOPMENT/'cohort48.jsonl')}
    cost=fit_cost(episodes,known)
    replay=json.loads((source/'TRACE_VERIFY_REPLAY.json').read_text())
    assert replay['metrics']['rescued']==3 and replay['metrics']['harmed']==0
    expose=SLATE/'EXPOSURE_AUDIT.json'
    all_eval=read_jsonl(SLATE/'eval128.jsonl')
    candidates=[r for r in all_eval if r['id'] not in known]
    assert len(candidates)==len({r['id'] for r in candidates})==80
    ROOT.mkdir()
    data,run,control=ROOT/'cohort80.jsonl',ROOT/'run.json',ROOT/'controller.json'
    with data.open('x') as handle:
        for row in candidates:
            append(handle,row)
    config=json.loads(SOURCE_RUN.read_text())
    config.update(name=JOB,seeds=list(SEEDS))
    config['data'].update(path=data.name,split='test',limit=None)
    write(run,config)
    write(control,dict(run_config=run.name,checkpoints=[256],remaining_tokens=4608,
                       step_tokens=512,repeats=1,actions=list(ACTIONS)))
    sources=(*V7_SOURCES,'verify_budgeted_online','verify_budgeted_fit','analyze_verify_early',
             'analyze_verify_budgeted','verify_distill','verify_distill_online','verify_native_online',
             'verify_finalize_distill','verify_finalize_online','verify_concise_transfer',
             'verify_trace_arithmetic','verify_proof_online')
    files=[data,run,control,expose,ORIGINAL,source/'AUDIT.json',source/'TRACE_VERIFY_REPLAY.json',
           Path('voc_controller/actions.py'),*(Path('stochastic_voc')/f'{name}.py' for name in sources)]
    reg=ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),question_ids=[r['id'] for r in candidates],seeds=list(SEEDS),
        arms=list(ARMS),dataset='SVAMP independent remainder',reason_cap=REASON_CAP,answer_cap=ANSWER_CAP,
        temperature=TEMPERATURE,accuracy_target=.001,token_saving_target=.50,
        frozen_weights=True,cost_model=cost,confirmation_generated=False,
        policy='Reuse the original prompt and 64 native thinking tokens, then answer at temperature 0.20. '
               'VERIFY terminal arithmetic only with a grounded witness. Independently RESTART malformed '
               'responses that remain unresolved, then use original greedy if restart is malformed.',
        sha256={str(path):digest(path) for path in files}))
    print(digest(reg))


def scored(problem,ref,first_state,first,witness,restart_state,restart):
    def output(action,states,branches,text,fallback=False):
        return dict(action=action,fallback=fallback,
            correct=ref['correct'] if fallback else grade_answer(text,problem.answer,problem.grader).correct,
            full_generated_tokens=sum(len(s.reasoning) for s in states)
                +sum(b['generated_tokens'] for b in branches)+(ref['full_generated_tokens'] if fallback else 0),
            input_tokens_submitted=sum(len(s.prompt) for s in states)
                +sum(b['input_tokens_submitted'] for b in branches)+(ref['input_tokens_submitted'] if fallback else 0))
    before=output('STOP',(first_state,),(first,),first['text'])
    verified=witness['text'] if witness else first['text']
    checked=output('VERIFY' if witness else 'STOP',(first_state,),(first,),verified)
    main=checked
    if restart is not None:
        main=output('RESTART',(first_state,restart_state),(first,restart),restart['text'],
                    not valid(restart['text']))
    return main,ref,before,checked


def collect(reg,sha,out,deadline):
    plan=verify_inputs(reg,sha)
    cfg,_,bank,backend,root,manifest=initialize(reg.with_name('controller.json'),out,JOB)
    prior=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    model=prior.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==model[k] for k in IDENTITY)
    assert {p.id for p in bank}==set(plan['question_ids']) and list(cfg.seeds)==plan['seeds']
    pairs=[(p,seed) for p in bank for seed in cfg.seeds]
    manifest.update(status='running',registration_sha256=sha,started_utc=utc(),completed_states=0,
                    completed_forks=0,errors=0,confirmation_generated=False,benchmark='SVAMP')
    write(root/'manifest.json',manifest)
    try:
        with (root/'episodes.jsonl').open('x') as episodes,(root/'records.jsonl').open('x') as records:
            for offset in range(0,len(pairs),BATCH):
                check_deadline(deadline)
                batch=pairs[offset:offset+BATCH]
                states=checkpoint(backend,batch,256)
                specs={}
                for i,((p,seed),s) in enumerate(zip(batch,states,strict=True)):
                    if s.finish_reason=='eos':
                        raise RuntimeError('Unexpected original reasoning EOS')
                    choice=prior.predict(s,eligible(s,512,4096))[0]
                    specs[i]=(s,choice,derived_seed(seed,s.id,JOB+'-original'),p)
                reference=original_actions(backend,specs)
                fast=checkpoint(backend,batch,REASON_CAP)
                estimated=[predicted(p.question,plan['cost_model']) for p,_ in batch]
                native=backend.sampling
                backend.sampling=replace(native,temperature=TEMPERATURE)
                try:
                    first=finalizations(backend,batch,fast,JOB+'-answer',ANSWER_CAP)
                    checked,timing,restart_needed=[],[],[]
                    for i,((p,_),draft) in enumerate(zip(batch,first,strict=True)):
                        now=perf_counter()
                        proof=check_terminal(p.question,draft['text'])
                        checked.append(proof)
                        timing.append(perf_counter()-now)
                        if not valid(proof['text'] if proof else draft['text']):
                            restart_needed.append(i)
                    committed=utc()
                    pending=[batch[i] for i in restart_needed]
                    backend.sampling=native
                    independent=restart_checkpoints(backend,pending) if pending else []
                    backend.sampling=replace(native,temperature=TEMPERATURE)
                    restart=finalizations(backend,pending,independent,JOB+'-restart',ANSWER_CAP) if pending else []
                finally:
                    backend.sampling=native
                recovered={i:(s,r) for i,s,r in zip(restart_needed,independent,restart,strict=True)}
                for i,(p,seed) in enumerate(batch):
                    s,outcome=recovered.get(i,(None,None))
                    ref=standard_record(reference[i],states[i],'ORIGINAL')
                    append(episodes,dict(problem_id=p.id,seed=seed,reference_state=states[i].to_dict(),
                        reference=reference[i],state=fast[i].to_dict(),first=first[i],proof=checked[i],
                        restart_state=s.to_dict() if s else None,restart=outcome,
                        verification_cpu_s=timing[i],forecast=estimated[i],decision_utc=committed))
                    results=scored(p,ref,fast[i],first[i],checked[i],s,outcome)
                    for arm,result in zip(ARMS,results,strict=True):
                        append(records,dict(result,arm=arm,problem_id=p.id,seed=seed))
                    manifest['completed_states']+=1
                    manifest['completed_forks']+=2+int(i in recovered)
                write(root/'manifest.json',manifest)
                print(json.dumps(dict(event='trace_arithmetic_eval',states=manifest['completed_states'])),flush=True)
        manifest['status']='complete'
    except BaseException as exc:
        manifest.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc']=utc()
        write(root/'manifest.json',manifest)


def audit(source,destination):
    reg=ROOT/'REGISTRATION.json'
    plan=verify_inputs(reg,digest(reg))
    manifest=json.loads((source/'manifest.json').read_text())
    assert manifest['status']=='complete' and not manifest['errors'] and not manifest['fixture_only']
    assert manifest['registration_sha256']==digest(reg) and not manifest['confirmation_generated']
    cfg,_=settings(ROOT/'controller.json')
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    episodes,rows=(read_jsonl(source/f'{n}.jsonl') for n in ('episodes','records'))
    expected={(q,s) for q in plan['question_ids'] for s in plan['seeds']}
    observed={(r['problem_id'],r['seed'],r['arm']):r for r in rows}
    assert expected=={(e['problem_id'],e['seed']) for e in episodes}
    assert len(episodes)==len(expected)==manifest['completed_states']
    assert len(rows)==len(observed)==len(expected)*len(ARMS)
    prior=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    arms={name:[] for name in ARMS}
    corrections=Counter()
    costs, timing=[], []
    for episode in episodes:
        pid,seed=episode['problem_id'],episode['seed']
        p=bank[pid]
        ob,raw=State.from_dict(episode['reference_state']),episode['reference']
        assert ob.problem_id==pid and ob.prefix_seed==seed and raw['state_id']==ob.id
        assert prior.predict(ob,eligible(ob,512,4096))[0]==raw['action']
        assert raw['cost']['complete'] and grade(dict(raw),p)['correct']==raw['correct']
        state=State.from_dict(episode['state'])
        restarted=State.from_dict(episode['restart_state']) if episode['restart_state'] else None
        assert all(s.problem_id==pid and s.prefix_seed==seed and len(s.reasoning)<=REASON_CAP
                   for s in (state,restarted) if s is not None)
        first=episode['first']
        proof=check_terminal(p.question,first['text'])
        assert proof==episode['proof']
        assert (episode['restart'] is None)==valid(proof['text'] if proof else first['text'])
        for item in (first,episode['restart']):
            if item is not None:
                gen=item['generation']
                assert item['generated_tokens']==(len(gen['token_ids']) if gen else 0)<=ANSWER_CAP
                assert item['text']==(gen['text'] if gen else '')
        expected_tokens=predicted(p.question,plan['cost_model'])
        assert abs(expected_tokens-episode['forecast'])<1e-6
        costs.append((expected_tokens,first['generated_tokens']))
        timing.append(episode['verification_cpu_s'])
        ref=standard_record(raw,ob,'ORIGINAL')
        result=scored(p,ref,state,first,proof,restarted,episode['restart'])
        if proof:
            before,after=result[2]['correct'],result[3]['correct']
            corrections.update({proof['reason']:1},rescued=int(after and not before),harmed=int(before and not after))
        for name,metrics in zip(ARMS,result,strict=True):
            r=observed[pid,seed,name]
            assert all(r[k]==v for k,v in metrics.items())
            arms[name].append(r)
    x,y=arms['proof_with_restart'],arms['original70_greedy']
    observed_total=sum(obs for _,obs in costs)
    prior_mean=plan['cost_model']['bias']
    write(destination,dict(status='audited',dataset='SVAMP',questions=len(bank),paired_states=len(expected),
        model=manifest['model']['model_id'],primary=effect(x,y),corrections=corrections,reserved_used=False,
        verifier_cpu_mean_s=mean(timing),
        cost_forecast=dict(predicted=mean(pred for pred,_ in costs),observed=observed_total/len(costs),
            wape=sum(abs(pred-obs) for pred,obs in costs)/observed_total,
            constant_wape=sum(abs(prior_mean-obs) for _,obs in costs)/observed_total),
        per_seed={str(s):effect([r for r in x if r['seed']==s],[r for r in y if r['seed']==s]) for s in plan['seeds']},
        arms={name:dict(correct=sum(r['correct'] for r in arr),accuracy=mean(r['correct'] for r in arr),
                        output=mean(r['full_generated_tokens'] for r in arr),
                        actions=dict(Counter(r['action'] for r in arr))) for name,arr in arms.items()},
        hashes={n:digest(source/n) for n in ('manifest.json','episodes.jsonl','records.jsonl')}))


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
