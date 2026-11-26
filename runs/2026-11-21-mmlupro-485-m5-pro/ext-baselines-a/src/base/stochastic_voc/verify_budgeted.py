"""Acquire graded 16-token native exits and explicit semantic VERIFY routes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_arithmetic_repair import repair
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, SOURCE_RUN, verify_inputs
from stochastic_voc.verify_early import final_request, state_at
from voc_baseline.config import load_config
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import new_output, read_jsonl
from voc_controller.state import State, verification


JOB='verify-budgeted-bridge-v7'
ROOT=Path('research/stochastic_voc')/JOB
CAPS={'STOP':16,'VERIFY96':96,'VERIFY128':128}
SEEDS=(78131,78133)
BATCH=16
V7_SOURCES=('budget_online_analysis','verify_gate','verify_gate_bridge','verify_gate_fit','verify_draft','verify_draft_bridge',
     'verify_draft_fit','verify_draft_online','verify_early','verify_early_fit','verify_early_online',
     'verify_shorter','verify_shorter_fit','verify_shorter_online','verify_arithmetic_repair','verify_budgeted')


def checked_request(backend,state,seed,action):
    request,cap,seed,thinking=final_request(backend,state,seed)
    if action=='STOP':
        return request,cap,seed,thinking
    claim=verification(state.text)
    review='\nCheck that every quantity requested is included. Check units, totals and arithmetic before answering.\n'
    if claim:
        review+=(f"Arithmetic check: {claim['claim']}. Computed result {claim['computed_left']}. "
                 f"Equality valid: {claim['valid']}.\n")
    boundary=len(state.prompt)+len(state.reasoning)
    return request[:boundary]+backend.encode(review)+request[boundary:],cap,seed,thinking


def final_grade(text,gold,grader):
    correction=repair(text)
    grade=grade_answer(correction or text,gold,grader)
    return grade,correction


def register():
    from stochastic_voc.restart_retained import V3, checked_source

    if ROOT.exists():
        raise FileExistsError(ROOT)
    old=json.loads(ORIGINAL.read_text())['collection_manifest']['model']
    audit=json.loads((V3/'AUDIT.json').read_text())
    rows,raw=checked_source(V3,audit,{k:old[k] for k in IDENTITY[:-1]},'v3')
    train=[r for r in rows if r['partition']=='train']
    ordered=sorted(train,key=lambda r:derived_seed(SEEDS[0],r['state_id'],JOB+'-order'))
    assert len(ordered)==len({r['state']['problem_id'] for r in ordered})==256
    gold=Path('research/stochastic_voc/development-v3/collect320.jsonl')
    by_id={q['id']:q for q in read_jsonl(gold)}
    ROOT.mkdir()
    data,run=ROOT/'training256.jsonl',ROOT/'run.json'
    with data.open('x') as handle:
        for r in ordered:
            answer=by_id[r['state']['problem_id']]
            assert r['state']['question']==answer['question']
            label={a:[dict(correct=x['correct'],tokens=x['cost']['generated_tokens'])
                      for x in raw[r['state_id'],a]] for a in r['eligible']}
            append(handle,dict(state_id=r['state_id'],state=r['state'],eligible=r['eligible'],
                gold=answer['answer'],grader=answer['grader'],historical=label))
    write(run,json.loads(SOURCE_RUN.read_text()))
    paths=[data,run,ORIGINAL,*(Path('stochastic_voc')/f'{m}.py' for m in V7_SOURCES)]
    reg=ROOT/'REGISTRATION.json'
    write(reg,dict(job=JOB,created_utc=utc(),questions=256,source=str(data),seeds=list(SEEDS),caps=CAPS,
        historical_collection_sha256=digest(V3/'AUDIT.json'),model={k:old[k] for k in IDENTITY},
        training_only=True,confirmation_generated=False,
        objective='Predict the paired value of an explicit check of the requested quantities, units and arithmetic.',
        sha256={str(p):digest(p) for p in paths}))
    print(digest(reg))


def collect(reg,sha,out,deadline):
    from voc_baseline.vllm_backend import VLLMBackend

    plan=verify_inputs(reg,sha)
    cards=read_jsonl(plan['source'])
    assert len(cards)==plan['questions'] and plan['caps']==CAPS and plan['seeds']==list(SEEDS)
    cfg=load_config(reg.with_name('run.json'))
    backend=VLLMBackend(cfg.model,cfg.sampling)
    assert not backend.fixture_only and all(backend.metadata[k]==v for k,v in plan['model'].items())
    root=new_output(out)
    stats=dict(status='running',registration_sha256=sha,created_utc=utc(),completed_states=0,
        completed_forks=0,errors=0,model=backend.metadata,training_only=True,confirmation_generated=False)
    try:
        with (root/'rollouts.jsonl').open('x') as handle:
            for offset in range(0,len(cards),BATCH):
                batch=cards[offset:offset+BATCH]
                full=[State.from_dict(row['state']) for row in batch]
                opportunities={action:[state_at(backend,state,cap) for state in full]
                               for action,cap in CAPS.items()}
                observations=[{action:[] for action in CAPS} for _ in batch]
                for seed in SEEDS:
                    for action,states in opportunities.items():
                        check_deadline(deadline)
                        requests=[checked_request(backend,state,derived_seed(seed,old.id,JOB+'-'+action),action)
                                  for state,old in zip(states,full,strict=True)]
                        generated=backend.generate_many(requests)
                        for row,state,answer,found in zip(batch,states,generated,observations,strict=True):
                            score,correction=final_grade(answer.text,row['gold'],row['grader'])
                            found[action].append(dict(final=asdict(answer),correct=score.correct,repair=correction,
                                full_tokens=len(state.reasoning)+len(answer.token_ids),seed=seed))
                        stats['completed_forks']+=len(states)
                for state,first,label in zip(full,opportunities['STOP'],observations,strict=True):
                    append(handle,dict(state_id=state.id,early=first.to_dict(),arms=label))
                stats['completed_states']+=len(batch)
                write(root/'manifest.json',stats)
                print(json.dumps(dict(event='semantic_review_training',states=stats['completed_states'])),flush=True)
        stats['status']='complete'
    except BaseException as error:
        stats.update(status='interrupted',errors=1,failure=f'{type(error).__name__}: {error}')
        raise
    finally:
        stats['finished_utc']=utc()
        write(root/'manifest.json',stats)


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
