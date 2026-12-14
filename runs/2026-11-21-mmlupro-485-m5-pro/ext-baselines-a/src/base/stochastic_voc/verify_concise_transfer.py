"""Prospective transfer of a frozen native low-temperature finalizer to SVAMP."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
from statistics import mean

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_budgeted import effect
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted import BATCH, V7_SOURCES
from stochastic_voc.verify_budgeted_online import checkpoint, original_actions, standard_record
from stochastic_voc.verify_distill_online import valid
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from stochastic_voc.verify_early import state_at
from stochastic_voc.verify_finalize_online import finalizations, restart_checkpoints, signal
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade, initialize, read_jsonl, settings
from voc_controller.state import ACTIONS, State, eligible


JOB = 'verify-concise-transfer-v15'
ROOT = Path('research/stochastic_voc') / JOB
SLATE = ROOT.with_name('verify-symbolic-svamp-v13-slate')
SEEDS = (87221, 87223)
ARMS = ('gated_concise64','original70_greedy','base64_t20','concise64','concise32','always_verify')
PROMPT = ('Solve this mathematics problem carefully. In the final response, show only the essential '
          'arithmetic in a few lines, followed by one numeric answer in \\boxed{{}}.\n\nProblem:\n{question}')
TEMPERATURE = .20
REASON_CAP = 64
ANSWER_CAP = 512


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    exposure = SLATE/'EXPOSURE_AUDIT.json'
    selection = json.loads(exposure.read_text())
    bank = read_jsonl(SLATE/'eval128.jsonl')
    assert {r['id'].rsplit(':',1)[1] for r in bank}==set(selection['source_ids']['eval'])
    development = {r['id'].rsplit(':',1)[1] for r in read_jsonl(SLATE/'dev672.jsonl')}
    assert not development & set(selection['source_ids']['eval'])
    order = sorted(bank,key=lambda row:derived_seed(SEEDS[0],row['id'],JOB+'-order'))
    candidates = order[:48]
    ROOT.mkdir()
    data, run, controller = ROOT/'cohort48.jsonl', ROOT/'run.json', ROOT/'controller.json'
    with data.open('x') as handle:
        for row in candidates:
            append(handle,row)
    config = json.loads(SOURCE_RUN.read_text())
    config.update(name=JOB,seeds=list(SEEDS))
    config['data'].update(path=data.name,split='test',limit=None)
    write(run,config)
    write(controller,dict(run_config=run.name,checkpoints=[256],remaining_tokens=4608,step_tokens=512,
                          repeats=1,actions=list(ACTIONS)))
    calibration = Path('outputs/stochastic-verify-mix-screen-v14-shared-61324302/AUDIT.json')
    estimate = json.loads(calibration.read_text())['arms']['base64_t20']['tokens']-64
    sources = (*V7_SOURCES,'verify_budgeted_online','verify_budgeted_fit','analyze_verify_early',
               'analyze_verify_budgeted','verify_distill','verify_distill_online','verify_native_online',
               'verify_finalize_distill','verify_finalize_online','verify_concise_transfer')
    paths = [data,run,controller,exposure,calibration,ORIGINAL,Path('voc_controller/actions.py'),
             *(Path('stochastic_voc')/f'{name}.py' for name in sources)]
    reg = ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),question_ids=[row['id'] for row in candidates],
          seeds=list(SEEDS),arms=list(ARMS),dataset='SVAMP official',outcomes_previously_seen=False,
          confirmation_generated=False,accuracy_target=.001,token_saving_target=.50,
          frozen_weights=True,temperature=TEMPERATURE,reason_cap=REASON_CAP,answer_cap=ANSWER_CAP,
          forecast_final_tokens=estimate,
          route='Malformed concise output triggers independent RESTART. Otherwise a native or arithmetic '
                'conflict, explicit uncertainty, or at least four quantities with rate language triggers '
                'semantic VERIFY. An invalid review triggers RESTART. Original greedy handles invalid restart.',
          sha256={str(p):digest(p) for p in paths}))
    print(digest(reg))


def concise_states(backend,batch):
    requests=[]
    for p,seed in batch:
        prompt=backend.tokenizer.apply_chat_template(
            [{'role':'user','content':PROMPT.format(question=p.question)}],tokenize=True,
            add_generation_prompt=True,enable_thinking=True)
        ids=list(prompt)+backend.encode('<think>\n')
        requests.append((ids,REASON_CAP,derived_seed(seed,p.id,'checkpoint'),True))
    generated=backend.generate_many(requests)
    return [State(p.id,p.question,tuple(call[0]),tuple(g.token_ids),g.text,g.finish_reason,4608,seed,g.elapsed_s)
            for (p,seed),call,g in zip(batch,requests,generated,strict=True)]


def route(state,draft):
    reason=signal(state,draft)
    if reason!='accept':
        return reason
    count=len(re.findall(r'(?<!\w)\d+(?:\.\d+)?',state.question))
    q=state.question.lower()
    if count>=4 and any(part in q for part in (' each ',' per ',' every ',' times ')):
        return 'multi_step_rate'
    return 'accept'


def variants(problem,ref,compact,short,standard,independent,main,short_out,normal,review,restarted,decision):
    def record(action,states,answers,text,fallback=False):
        return dict(action=action,fallback=fallback,
            correct=ref['correct'] if fallback else grade_answer(text,problem.answer,problem.grader).correct,
            full_generated_tokens=sum(len(s.reasoning) for s in states)+sum(x['generated_tokens'] for x in answers)
                +(ref['full_generated_tokens'] if fallback else 0),
            input_tokens_submitted=sum(len(s.prompt) for s in states)+sum(x['input_tokens_submitted'] for x in answers)
                +(ref['input_tokens_submitted'] if fallback else 0))
    draft=record('STOP',(compact,),(main,),main['text'])
    restart=record('RESTART',(compact,independent),(main,restarted),restarted['text'],not valid(restarted['text']))
    if valid(review['text']):
        checked=record('VERIFY',(compact,),(main,review),review['text'])
    else:
        checked=record('RESTART',(compact,independent),(main,review,restarted),restarted['text'],
                       not valid(restarted['text']))
    policy=checked
    if decision=='accept':
        policy=draft
    elif decision=='malformed':
        policy=restart
    return (policy,ref,record('STOP',(standard,),(normal,),normal['text']),draft,
            record('STOP',(short,),(short_out,),short_out['text']),checked)


def collect(reg,sha,out,deadline):
    plan=verify_inputs(reg,sha)
    cfg,_,bank,backend,root,manifest=initialize(reg.with_name('controller.json'),out,JOB)
    prior=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    runtime=prior.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==runtime[k] for k in IDENTITY)
    assert {p.id for p in bank}==set(plan['question_ids']) and list(cfg.seeds)==plan['seeds']
    cases=[(p,seed) for p in bank for seed in cfg.seeds]
    manifest.update(status='running',registration_sha256=sha,started_utc=utc(),completed_states=0,
                    completed_forks=0,errors=0,confirmation_generated=False,benchmark='SVAMP')
    write(root/'manifest.json',manifest)
    try:
        with (root/'episodes.jsonl').open('x') as eps,(root/'records.jsonl').open('x') as saved:
            for offset in range(0,len(cases),BATCH):
                check_deadline(deadline)
                batch=cases[offset:offset+BATCH]
                base=checkpoint(backend,batch,256)
                specs={}
                for i,((p,seed),state) in enumerate(zip(batch,base,strict=True)):
                    if state.finish_reason=='eos':
                        raise RuntimeError('Unexpected EOS in original reasoning checkpoint')
                    action=prior.predict(state,eligible(state,512,4096))[0]
                    specs[i]=(state,action,derived_seed(seed,state.id,JOB+'-original'),p)
                outcomes=original_actions(backend,specs)
                standard=checkpoint(backend,batch,REASON_CAP)
                compact=concise_states(backend,batch)
                short=[s if len(s.reasoning)<=32 else state_at(backend,s,32) for s in compact]
                independent=restart_checkpoints(backend,batch)
                sampling=backend.sampling
                backend.sampling=replace(sampling,temperature=TEMPERATURE)
                try:
                    main=finalizations(backend,batch,compact,JOB+'-same64',ANSWER_CAP)
                    short_out=finalizations(backend,batch,short,JOB+'-short32',ANSWER_CAP)
                    normal=finalizations(backend,batch,standard,JOB+'-same64',4096)
                    restarted=finalizations(backend,batch,independent,JOB+'-restart',ANSWER_CAP)
                finally:
                    backend.sampling=sampling
                signal_before=[route(s,out) for s,out in zip(compact,main,strict=True)]
                committed=utc()
                review=finalizations(backend,batch,compact,JOB+'-verify',1024,main)
                for i,(p,seed) in enumerate(batch):
                    ref=standard_record(outcomes[i],base[i],'ORIGINAL')
                    states=(compact[i],short[i],standard[i],independent[i])
                    answers=(main[i],short_out[i],normal[i],review[i],restarted[i])
                    decision=signal_before[i]
                    append(eps,dict(problem_id=p.id,seed=seed,reference_state=base[i].to_dict(),
                        reference=outcomes[i],states=[s.to_dict() for s in states],
                        answers=answers,decision=decision,committed_utc=committed))
                    metrics=variants(p,ref,*states,*answers,decision)
                    for arm,result in zip(ARMS,metrics,strict=True):
                        append(saved,dict(result,arm=arm,problem_id=p.id,seed=seed))
                    manifest['completed_states']+=1
                    manifest['completed_forks']+=6
                write(root/'manifest.json',manifest)
                print(json.dumps(dict(event='concise_transfer',states=manifest['completed_states'])),flush=True)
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
    keyed={(r['problem_id'],r['seed'],r['arm']):r for r in rows}
    assert expected=={(r['problem_id'],r['seed']) for r in episodes}
    assert len(episodes)==len(expected)==manifest['completed_states']
    assert len(rows)==len(keyed)==len(expected)*len(ARMS)
    prior=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    arms={name:[] for name in ARMS}
    signals={}
    actual_cost=[]
    for ep in episodes:
        pid,seed=ep['problem_id'],ep['seed']
        p=bank[pid]
        original,raw=State.from_dict(ep['reference_state']),ep['reference']
        assert original.problem_id==pid and original.prefix_seed==seed and raw['state_id']==original.id
        assert prior.predict(original,eligible(original,512,4096))[0]==raw['action']
        assert raw['cost']['complete'] and grade(dict(raw),p)['correct']==raw['correct']
        ref=standard_record(raw,original,'ORIGINAL')
        states=[State.from_dict(x) for x in ep['states']]
        assert all(s.problem_id==pid and s.prefix_seed==seed and len(s.reasoning)<=64 for s in states)
        assert states[1].reasoning==states[0].reasoning[:32]
        answers=ep['answers']
        for item,cap in zip(answers,(ANSWER_CAP,ANSWER_CAP,4096,1024,ANSWER_CAP),strict=True):
            g=item['generation']
            assert item['generated_tokens']==(len(g['token_ids']) if g else 0)<=cap
            assert item['text']==(g['text'] if g else '')
        decision=route(states[0],answers[0])
        assert decision==ep['decision']
        metrics=variants(p,ref,*states,*answers,decision)
        actual_cost.append(answers[0]['generated_tokens'])
        primary,_,_,direct,_,always=metrics
        signals.setdefault(decision,Counter()).update(states=1,
            review_rescued=int(always['correct'] and not direct['correct']),
            review_harmed=int(direct['correct'] and not always['correct']),
            deployed_correct=int(primary['correct']))
        for name,result in zip(ARMS,metrics,strict=True):
            record=keyed[pid,seed,name]
            assert all(record[k]==v for k,v in result.items())
            arms[name].append(record)
    pred=plan['forecast_final_tokens']
    first,ref=arms['gated_concise64'],arms['original70_greedy']
    write(destination,dict(status='audited',dataset='SVAMP',questions=len(bank),paired_states=len(expected),
        model=manifest['model']['model_id'],primary=effect(first,ref),signals=signals,reserved_used=False,
        final_cost_forecast=dict(predicted=pred,observed=mean(actual_cost),wape=sum(abs(v-pred) for v in actual_cost)/sum(actual_cost)),
        per_seed={str(s):effect([r for r in first if r['seed']==s],[r for r in ref if r['seed']==s])
                  for s in plan['seeds']},
        arms={name:dict(correct=sum(r['correct'] for r in arr),accuracy=mean(r['correct'] for r in arr),
                        output=mean(r['full_generated_tokens'] for r in arr),
                        actions=dict(Counter(r['action'] for r in arr))) for name,arr in arms.items()},
        hashes={name:digest(source/name) for name in ('manifest.json','episodes.jsonl','records.jsonl')}))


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
