"""Limit expensive answer tails and restart independently when the cap leaves no answer."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.analyze_verify_budgeted import effect
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted import BATCH
from stochastic_voc.verify_budgeted_online import checkpoint, original_actions, standard_record
from stochastic_voc.verify_dependency_arithmetic import check_chain
from stochastic_voc.verify_distill_online import valid
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, verify_inputs
from stochastic_voc.verify_finalize_online import finalizations
from stochastic_voc.verify_proof_online import ARMS, REASON_CAP, TEMPERATURE, features, scored
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade, initialize, read_jsonl, settings
from voc_controller.state import ACTIONS, State, eligible


JOB = 'verify-tail-online-v18'
ROOT = Path('research/stochastic_voc')/JOB
SLATE = ROOT.with_name(JOB+'-slate')
SEEDS = (90203, 90217)
CAP = 384
PRIOR_JOB = 'verify-proof-online-v16'
DEV_JOB = 'verify-concise-transfer-v15'


def fit_cost():
    from scipy.optimize import minimize

    questions, outputs, groups = [], [], []
    for job,length in ((DEV_JOB,48),(PRIOR_JOB,80)):
        panel=Path(f'outputs/stochastic-{job}-shared-61324302/retrieved/outputs/stochastic-{job}')
        bank={r['id']:r for r in read_jsonl(Path('research/stochastic_voc')/job/f'cohort{length}.jsonl')}
        for row in read_jsonl(panel/'episodes.jsonl'):
            pid=row['problem_id']
            branch=row['answers'][2] if job==DEV_JOB else row['first']
            questions.append(features(bank[pid]['question']))
            outputs.append(min(CAP,branch['generated_tokens']))
            groups.append(derived_seed(90821,pid,JOB)%8)
    x,y,fold=np.array(questions),np.array(outputs,dtype=float),np.array(groups)

    def fit(index,penalty):
        center=x[index].mean(axis=0)
        scale=x[index].std(axis=0)
        scale[scale<1e-8]=1.
        z=(x[index]-center)/scale
        design=np.column_stack((np.ones(len(z)),z))
        target=y[index]
        med=float(np.median(target))
        start=np.r_[med,np.zeros(z.shape[1])]
        if penalty is None:
            return center,scale,start
        def loss(beta):
            diff=design@beta-target
            smooth=np.sqrt(diff**2+16.)
            cost=smooth.sum()+penalty*(beta[1:]@beta[1:])
            grad=design.T@(diff/smooth)+np.r_[0.,2.*penalty*beta[1:]]
            return cost,grad
        found=minimize(loss,start,jac=True,method='L-BFGS-B')
        assert found.success
        return center,scale,found.x

    candidates={}
    for penalty in (None,.25,1.,4.):
        estimate=np.zeros(len(y))
        for k in range(8):
            test=fold==k
            center,scale,beta=fit(~test,penalty)
            estimate[test]=np.clip(beta[0]+((x[test]-center)/scale)@beta[1:],1.,CAP)
        candidates[penalty]=float(np.abs(estimate-y).sum()/y.sum())
    best=min(candidates,key=candidates.get)
    center,scale,beta=fit(np.ones(len(y),dtype=bool),best)
    return dict(mean=center.tolist(),scale=scale.tolist(),bias=float(beta[0]),weights=beta[1:].tolist(),
                training_pairs=len(y),loss='Smoothed absolute error',penalty=best,
                constant_median=float(np.median(y)),constant_mean=float(y.mean()),
                development_oof={str(k):v for k,v in candidates.items()})


def predict(question,model):
    vector=(np.array(features(question))-model['mean'])/model['scale']
    return float(np.clip(model['bias']+vector@model['weights'],1,CAP))


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    data,exposure=SLATE/'eval80.jsonl',SLATE/'EXPOSURE_AUDIT.json'
    candidates=read_jsonl(data)
    ids={r['id'] for r in candidates}
    assert len(candidates)==len(ids)==80
    assert {v.rsplit(':',1)[1] for v in ids}==set(json.loads(exposure.read_text())['source_ids']['eval'])
    previous=ROOT.with_name(PRIOR_JOB)/'REGISTRATION.json'
    policy=json.loads(previous.read_text())
    assert not ids&set(policy['question_ids'])
    reply=Path(f'outputs/stochastic-{PRIOR_JOB}-shared-61324302/FINAL_CAP_DEVELOPMENT_REPLAY.json')
    panels=json.loads(reply.read_text())['panels']
    assert all(panel[str(CAP)]['accuracy_delta_pp']>=.1 and panel[str(CAP)]['saving']>=50
               for panel in panels.values())
    costs=fit_cost()
    ROOT.mkdir()
    run,control,cohort=ROOT/'run.json',ROOT/'controller.json',ROOT/'cohort80.jsonl'
    config=json.loads(previous.with_name('run.json').read_text())
    config.update(name=JOB,seeds=list(SEEDS))
    config['data'].update(path=cohort.name,split='test',limit=None)
    write(run,config)
    spec=json.loads(previous.with_name('controller.json').read_text())
    spec.update(run_config=run.name)
    write(control,spec)
    with cohort.open('x') as out:
        for row in candidates:
            append(out,row)
    pinned=[Path(p) for p in policy['sha256'] if p.startswith(('stochastic_voc/','voc_controller/'))]
    files=[cohort,run,control,exposure,ORIGINAL,reply,*pinned,
           Path('stochastic_voc/verify_dependency_arithmetic.py'),Path('stochastic_voc/verify_tail_online.py')]
    write(ROOT/'REGISTRATION.json',dict(job=JOB,created_utc=utc(),question_ids=[r['id'] for r in candidates],
        seeds=list(SEEDS),arms=list(ARMS),dataset='SVAMP additional unseen groups',reason_cap=REASON_CAP,
        answer_cap=CAP,temperature=TEMPERATURE,frozen_weights=True,accuracy_target=.001,output_saving_target=.50,
        cost_model=costs,confirmation_generated=False,
        policy='Original native 64-token reasoning and 0.20 finalization capped at 384 tokens. Use grounded '
               'arithmetic checks. An unresolved answer triggers an independent original70 solve. '
               'A malformed restart invokes the paired original ref with all computation charged.',
        sha256={str(p):digest(p) for p in files}))
    print(digest(ROOT/'REGISTRATION.json'))


def original_pass(backend,adapter,batch,stage):
    states=checkpoint(backend,batch,256)
    specs={}
    for i,((p,seed),s) in enumerate(zip(batch,states,strict=True)):
        if s.finish_reason=='eos':
            if stage=='original':
                raise ValueError('Unexpected EOS in the original checkpoint')
            continue
        action=adapter.predict(s,eligible(s,512,4096))[0]
        specs[i]=(s,action,derived_seed(seed,s.id,JOB+'-'+stage),p)
    return states,original_actions(backend,specs)


def restart_payload(raw):
    if raw is None:
        return dict(text='',generated_tokens=0,input_tokens_submitted=0)
    answer=raw.get('answer')
    return dict(text=answer['text'] if answer else '',generated_tokens=raw['cost']['generated_tokens'],
                input_tokens_submitted=raw['cost']['input_tokens_submitted'])


def collect(reg,sha,out,deadline):
    plan=verify_inputs(reg,sha)
    assert plan['answer_cap']==CAP
    config,_,bank,backend,root,stats=initialize(reg.with_name('controller.json'),out,JOB)
    router=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    original=router.artifact['collection_manifest']['model']
    assert not backend.fixture_only and all(backend.metadata[k]==original[k] for k in IDENTITY)
    assert {p.id for p in bank}==set(plan['question_ids']) and list(config.seeds)==plan['seeds']
    all_pairs=[(p,s) for p in bank for s in config.seeds]
    stats.update(status='running',registration_sha256=sha,started_utc=utc(),completed_states=0,
                 completed_forks=0,errors=0,confirmation_generated=False,benchmark='SVAMP')
    write(root/'manifest.json',stats)
    try:
        with (root/'episodes.jsonl').open('x') as eps,(root/'records.jsonl').open('x') as records:
            for offset in range(0,len(all_pairs),BATCH):
                check_deadline(deadline)
                batch=all_pairs[offset:offset+BATCH]
                refs, originals=original_pass(backend,router,batch,'original')
                initial=checkpoint(backend,batch,REASON_CAP)
                estimate=[predict(p.question,plan['cost_model']) for p,_ in batch]
                native=backend.sampling
                backend.sampling=replace(native,temperature=TEMPERATURE)
                try:
                    first=finalizations(backend,batch,initial,JOB+'-answer',CAP)
                finally:
                    backend.sampling=native
                proofs,timing,needed=[],[],[]
                for i,((p,_),initial_answer) in enumerate(zip(batch,first,strict=True)):
                    tick=perf_counter()
                    proof=check_chain(p.question,initial_answer['text'])
                    timing.append(perf_counter()-tick)
                    proofs.append(proof)
                    if not valid(proof['text'] if proof else initial_answer['text']):
                        needed.append(i)
                choice_utc=utc()
                restart=[]
                for i in needed:
                    p,seed=batch[i]
                    restart.append((p,derived_seed(seed,p.id,JOB+'-restart-seed')))
                restart_states,restart_raw=original_pass(backend,router,restart,'restart') if restart else ([],{})
                attempts={i:(state,restart_raw.get(j)) for j,(i,state) in enumerate(zip(needed,restart_states,strict=True))}
                for i,(p,seed) in enumerate(batch):
                    ref=standard_record(originals[i],refs[i],'ORIGINAL')
                    retry_state,retry_raw=attempts.get(i,(None,None))
                    payload=restart_payload(retry_raw) if i in attempts else None
                    rows=scored(p,ref,initial[i],first[i],proofs[i],retry_state,payload)
                    append(eps,dict(problem_id=p.id,seed=seed,reference_state=refs[i].to_dict(),
                        reference=originals[i],state=initial[i].to_dict(),first=first[i],
                        proof=proofs[i],restart_state=retry_state.to_dict() if retry_state else None,
                        restart_raw=retry_raw,forecast=estimate[i],verification_cpu_s=timing[i],committed_utc=choice_utc))
                    for arm,row in zip(ARMS,rows,strict=True):
                        append(records,dict(row,problem_id=p.id,seed=seed,arm=arm))
                    stats['completed_states']+=1
                    stats['completed_forks']+=2+int(i in needed)
                write(root/'manifest.json',stats)
                print(json.dumps(dict(event='bounded_finalization_eval',states=stats['completed_states'])),flush=True)
        stats['status']='complete'
    except BaseException as exc:
        stats.update(status='interrupted',errors=1,failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stats['finished_utc']=utc()
        write(root/'manifest.json',stats)


def audit(source,destination):
    reg=ROOT/'REGISTRATION.json'
    plan=verify_inputs(reg,digest(reg))
    stats=json.loads((source/'manifest.json').read_text())
    assert stats['status']=='complete' and not stats['errors'] and not stats['fixture_only']
    assert stats['registration_sha256']==digest(reg) and not stats['confirmation_generated']
    conf,_=settings(ROOT/'controller.json')
    bank={p.id:p for p in load_problems(conf.data)[0]}
    episodes,rows=(read_jsonl(source/f'{name}.jsonl') for name in ('episodes','records'))
    expected={(q,s) for q in plan['question_ids'] for s in plan['seeds']}
    lookup={(r['problem_id'],r['seed'],r['arm']):r for r in rows}
    assert expected=={(e['problem_id'],e['seed']) for e in episodes}
    assert len(episodes)==len(expected)==stats['completed_states']
    assert len(lookup)==len(rows)==len(expected)*len(ARMS)
    prior=FrozenQAdapter(ORIGINAL,expected_sha256=plan['sha256'][str(ORIGINAL)])
    arms,corrections={n:[] for n in ARMS},Counter()
    costs,timing=[],[]
    for episode in episodes:
        pid,seed=episode['problem_id'],episode['seed']
        p=bank[pid]
        base,ref_raw=State.from_dict(episode['reference_state']),episode['reference']
        assert base.problem_id==pid and base.prefix_seed==seed and ref_raw['state_id']==base.id
        assert prior.predict(base,eligible(base,512,4096))[0]==ref_raw['action']
        assert ref_raw['cost']['complete'] and grade(dict(ref_raw),p)['correct']==ref_raw['correct']
        initial=State.from_dict(episode['state'])
        assert initial.problem_id==pid and initial.prefix_seed==seed and len(initial.reasoning)<=REASON_CAP
        first=episode['first']
        generation=first['generation']
        assert first['generated_tokens']==(len(generation['token_ids']) if generation else 0)<=CAP
        assert first['text']==(generation['text'] if generation else '')
        proof=check_chain(p.question,first['text'])
        assert proof==episode['proof']
        retry_state=State.from_dict(episode['restart_state']) if episode['restart_state'] else None
        assert (retry_state is None)==valid(proof['text'] if proof else first['text'])
        retry_raw=episode['restart_raw']
        if retry_state:
            assert retry_state.prefix_seed==derived_seed(seed,pid,JOB+'-restart-seed')
            assert retry_state.problem_id==pid
            if retry_raw:
                assert retry_raw['state_id']==retry_state.id
                assert prior.predict(retry_state,eligible(retry_state,512,4096))[0]==retry_raw['action']
                assert retry_raw['cost']['complete'] and grade(dict(retry_raw),p)['correct']==retry_raw['correct']
            else:
                assert retry_state.finish_reason=='eos'
        payload=restart_payload(retry_raw) if retry_state else None
        ref=standard_record(ref_raw,base,'ORIGINAL')
        result=scored(p,ref,initial,first,proof,retry_state,payload)
        if proof:
            a,b=result[2]['correct'],result[3]['correct']
            corrections.update({proof['reason']:1},rescued=int(b and not a),harmed=int(a and not b))
        estimate=predict(p.question,plan['cost_model'])
        assert abs(estimate-episode['forecast'])<1e-6
        costs.append((estimate,first['generated_tokens']))
        timing.append(episode['verification_cpu_s'])
        for name,computed in zip(ARMS,result,strict=True):
            recorded=lookup[pid,seed,name]
            assert all(recorded[k]==v for k,v in computed.items())
            arms[name].append(recorded)
    x,y=arms['proof_with_restart'],arms['original70_greedy']
    total=sum(o for _,o in costs)
    cost_model=plan['cost_model']
    write(destination,dict(status='audited',dataset='SVAMP',questions=len(bank),paired_states=len(expected),
        model=stats['model']['model_id'],primary=effect(x,y),corrections=corrections,reserved_used=False,
        cost_forecast=dict(predicted=mean(p for p,_ in costs),observed=total/len(costs),
            wape=sum(abs(p-o) for p,o in costs)/total,
            constant_wape=sum(abs(cost_model['constant_mean']-o) for _,o in costs)/total,
            median_wape=sum(abs(cost_model['constant_median']-o) for _,o in costs)/total),
        verifier_cpu_mean_s=mean(timing),per_seed={str(s):effect([r for r in x if r['seed']==s],
                                                                [r for r in y if r['seed']==s]) for s in plan['seeds']},
        arms={name:dict(correct=sum(r['correct'] for r in arm),accuracy=mean(r['correct'] for r in arm),
            output=mean(r['full_generated_tokens'] for r in arm),
            actions=dict(Counter(r['action'] for r in arm))) for name,arm in arms.items()},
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
