"""Validate a frozen arithmetic retrieval action against Original70 on fresh questions."""

import argparse
from fractions import Fraction
from hashlib import sha256
import fcntl
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from stochastic_voc import continuation_gate as gate
from stochastic_voc import checkpoint_cost_forecast as cost
from stochastic_voc import mathqa_continuation_development as observed
from stochastic_voc import mathqa_program_retrieval_development as program
from stochastic_voc import mathqa_query_plan_development as features
from stochastic_voc import prepare_roundoff_mathqa as mathqa
from stochastic_voc import roundoff_mathqa_online as previous
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_controller.pipeline import read_jsonl, settings


NAME="mathqa-program-confirm-v1"
ROOT=mathqa.ROOT.with_name(NAME)
OUTPUT=Path("outputs")/f"stochastic-{NAME}-metal"
REG=ROOT/"REGISTRATION.json"
COHORT=ROOT/"cohort512.jsonl"
SEEDS=(101599,101603)
COUNT=512
MIN_SIMILARITY=.20
MIN_CONSENSUS=.65


def select():
    assert digest(mathqa.SOURCE)==mathqa.SOURCE_SHA
    with ZipFile(mathqa.SOURCE) as source:
        test=json.loads(source.read("test.json"))
        other={' '.join(item['Problem'].casefold().split()) for part in ('train.json','dev.json')
               for item in json.loads(source.read(part))}
    old={r['id'] for r in read_jsonl(mathqa.COHORT)}
    positions={int(q.rsplit(':',1)[1]) for q in old}
    seen={mathqa.exposure.signature(test[i]['Problem']) for i in positions}
    candidates=[]
    for i,item in enumerate(test):
        name=f"mathqa:test:{i}"
        body=' '.join(item['Problem'].split())
        group=mathqa.exposure.signature(body)
        if name in old or group in seen or body.casefold() in other:
            continue
        options=mathqa.numeric_options(item['options'])
        label=item['correct'].strip().lower()
        if not options or label not in options:
            continue
        question=body+' Answer choices are '+', '.join(x for x,_ in options.values())+'. Give the numerical value.'
        candidates.append((group,dict(id=name,question=question,answer=str(options[label][1]),grader='numeric_v2')))
    aliases,files=mathqa.corpus_aliases({g for g,_ in candidates}|{mathqa.exposure.signature(r['question']) for _,r in candidates})
    candidates.sort(key=lambda p:sha256(f"{NAME}|{p[1]['id']}".encode()).digest())
    eligible=[]
    for group,row in candidates:
        if group in aliases or group in seen or mathqa.exposure.signature(row['question']) in aliases:
            continue
        seen.add(group)
        eligible.append(row)
    assert len(eligible)>=COUNT
    return eligible[:COUNT],dict(questions=COUNT,eligible=len(eligible),previous_mathqa_questions_excluded=len(old),
                               files_scanned=files,pinned_archive_sha256=mathqa.SOURCE_SHA)


def accepted(value,similarity,consensus):
    return value is not None and similarity>=MIN_SIMILARITY and consensus>=MIN_CONSENSUS


def fit_original_cost(old):
    cfg,_=settings(previous.REG.with_name('controller.json'))
    bank={q.id:q for q in load_problems(cfg.data)[0]}
    x, output=[], []
    for _,control in observed.archived(old):
        x.append(features.query_features(bank[control['problem_id']]))
        output.append(control['output_tokens'])
    assert len(x)==800
    return cost.fit(np.asarray(x),np.asarray(output),48.)


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    old=verify_inputs(previous.REG,digest(previous.REG))
    cohort,receipt=select()
    ROOT.mkdir()
    with COHORT.open('x') as file:
        for row in cohort:
            file.write(json.dumps(row)+'\n')
    write(ROOT/'EXPOSURE_AUDIT.json',receipt)
    start=perf_counter()
    training=program.verified_bank()
    index=program.retrieval(training)
    setup=perf_counter()-start
    predictions={}
    lookup_seconds=[]
    for seed in SEEDS:
        current={}
        start=perf_counter()
        for row in cohort:
            value,similarity,consensus,_=program.propose(row['question'],training,index)
            current[row['id']]=str(value) if accepted(value,similarity,consensus) else None
        lookup_seconds.append(perf_counter()-start)
        assert not predictions or current==predictions
        predictions=current
    ledger=ROOT/'PROGRAM_DECISIONS.json'
    write(ledger,dict(predictions=predictions,lookup_seconds=lookup_seconds,index_setup_seconds=setup,
                      verified_train_programs=len(training)))
    run=json.loads(previous.REG.with_name('run.json').read_text())
    run.update(name=NAME,seeds=list(SEEDS))
    run['data']['path']=COHORT.name
    write(ROOT/'run.json',run)
    write(ROOT/'controller.json',json.loads(previous.REG.with_name('controller.json').read_text()))
    forecast=ROOT/'COST_FORECAST.json'
    write(forecast,dict(original70=fit_original_cost(old),program_output_tokens=0,
         learned_from_questions=400,source_audit_sha256=digest(previous.DEST/'AUDIT.json')))
    files={Path(x) for x in old['sha256'] if x.endswith('.py')}
    files.update((COHORT,ledger,ROOT/'EXPOSURE_AUDIT.json',ROOT/'run.json',ROOT/'controller.json',
                  Path(old['original']['path']),mathqa.SOURCE,Path(program.__file__),Path(__file__),forecast,
                  Path(cost.__file__),Path(features.__file__)))
    write(REG,dict(created_utc=utc(),ids=[r['id'] for r in cohort],seeds=list(SEEDS),original=old['original'],
         rule="Use the result of a supported arithmetic program if retrieval similarity is at least 0.20 and vote "
              "consensus is at least 0.65. Use the unchanged Original70 path everywhere else.",
         comparison="Partition the inference queue by the outcome-blind program decision. Execute all Original70 "
                    "reference batches once. The hybrid uses the identical observed generation on the fallback batches. "
                    "It suppresses program-handled batches and adds the actually measured program lookup time.",
         bootstrap="Resample complete hardware batches within program and fallback groups, keeping both seeds.",
         weights_frozen=True,sha256={str(x):digest(x) for x in sorted(files)}))
    print(json.dumps(dict(fresh_questions=COUNT,program_questions=sum(v is not None for v in predictions.values()),
                          training_programs=len(training),registered=utc())))


def groups(plan,predictions):
    by_status=[[q for q in plan['ids'] if (predictions[q] is not None)==use_program] for use_program in (True,False)]
    for status,ids in zip(('program','fallback'),by_status,strict=True):
        for i in range(0,len(ids),8):
            yield status,i//8,ids[i:i+8]


def collect(plan):
    backend,router,bank=gate.backend_for(REG,plan)
    assert set(bank)==set(plan['ids'])
    action=json.loads((ROOT/'PROGRAM_DECISIONS.json').read_text())['predictions']
    path=OUTPUT/'manifest.json'
    manifest=json.loads(path.read_text()) if path.exists() else dict(started=utc(),states=0)
    manifest.update(status='running',errors=0,states=0,registration_sha256=digest(REG),model=backend.metadata)
    previous.atomic(path,manifest)
    try:
        prompt=backend.prepare('What is one plus two?')
        backend.generate_many([(prompt,24,101611+i,True) for i in range(8)])
        for status,group,ids in groups(plan,action):
            for seed in SEEDS:
                done=OUTPUT/f'batches/{status}-{group:03}-{seed}.json'
                if done.exists():
                    old=json.loads(done.read_text())
                    assert old['registration_sha256']==digest(REG) and [r['problem_id'] for r in old['rows']]==ids
                else:
                    start=perf_counter()
                    rows=short.original(backend,router,[(bank[q],seed) for q in ids])
                    wall=perf_counter()-start
                    previous.atomic(done,dict(status=status,group=group,seed=seed,rows=rows,wall=wall,
                        hybrid_correct=[short.score(bank[q],r'\boxed{'+action[q]+'}') if action[q] else r['correct']
                                        for q,r in zip(ids,rows,strict=True)],registration_sha256=digest(REG)))
                manifest['states']+=len(ids)
                previous.atomic(path,manifest)
                print(json.dumps(dict(states=manifest['states'],stratum=status)),flush=True)
        manifest['status']='complete'
    except BaseException as exc:
        manifest.update(status='interrupted',errors=1,error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished']=utc()
        previous.atomic(path,manifest)


def audit(plan):
    path=OUTPUT/'manifest.json'
    manifest=json.loads(path.read_text())
    assert manifest['status']=='complete' and manifest['states']==2*COUNT and not manifest['errors']
    details=json.loads((ROOT/'PROGRAM_DECISIONS.json').read_text())
    predictions=details['predictions']
    predictor=json.loads((ROOT/'COST_FORECAST.json').read_text())
    cfg,_=settings(ROOT/'controller.json')
    problems={q.id:q for q in load_problems(cfg.data)[0]}
    query=np.asarray([features.query_features(problems[q]) for q in plan['ids']])
    expected_output=dict(zip(plan['ids'],cost.predict(predictor['original70'],query),strict=True))
    forecast_pairs=[]
    groups_by_status={'program':[],'fallback':[]}
    seed_correct=np.zeros((2,2),dtype=int)
    bank={r['id']:Fraction(r['answer']) for r in read_jsonl(COHORT)}
    for status,group,ids in groups(plan,predictions):
        aggregate=np.zeros(7)
        for i,seed in enumerate(SEEDS):
            record=json.loads((OUTPUT/f'batches/{status}-{group:03}-{seed}.json').read_text())
            rows=record['rows']
            assert [r['problem_id'] for r in rows]==ids and all(r['seed']==seed for r in rows)
            assert all(sum(r['ledger'].values())==r['output_tokens'] for r in rows)
            old=sum(r['correct'] for r in rows)
            hybrid=sum(record['hybrid_correct'])
            expected=sum(Fraction(predictions[q])==bank[q] for q in ids) if status=='program' else old
            assert hybrid==expected
            count=sum(r['output_tokens'] for r in rows)
            wall=record['wall']
            seed_correct[i]+=(old,hybrid)
            for q,row in zip(ids,rows,strict=True):
                forecast_pairs.append((expected_output[q],row['output_tokens']) if status=='fallback' else (0.,0.))
            aggregate+=np.asarray([len(ids),old,hybrid,count,count if status=='fallback' else 0,wall,
                                   wall if status=='fallback' else 0])
        groups_by_status[status].append(aggregate)
    program_batches=np.asarray(groups_by_status['program'])
    fallback_batches=np.asarray(groups_by_status['fallback'])
    assert len(program_batches) and len(fallback_batches)
    rg=np.random.default_rng(101701)
    def sample(rows):
        return rows[rg.integers(len(rows),size=(20000,len(rows)))].sum(axis=1)
    draws=sample(program_batches)+sample(fallback_batches)
    point=program_batches.sum(axis=0)+fallback_batches.sum(axis=0)
    assert point[0]==2*COUNT
    accepted=program_batches.sum(axis=0)
    expected,actual=np.asarray(forecast_pairs).T
    data=dict(questions=COUNT,states=int(point[0]),program_questions=int(accepted[0]/2),
        original_accuracy=float(point[1]/point[0]),hybrid_accuracy=float(point[2]/point[0]),
        accuracy_delta=float((point[2]-point[1])/point[0]),
        accuracy_ci95=np.quantile((draws[:,2]-draws[:,1])/draws[:,0],[.025,.975]).tolist(),
        separate_seed_accuracy_deltas=((seed_correct[:,1]-seed_correct[:,0])/COUNT).tolist(),
        program_answer_accuracy=float(accepted[2]/accepted[0]),original_accuracy_on_program_questions=float(accepted[1]/accepted[0]),
        original_tokens=float(point[3]/point[0]),hybrid_tokens=float(point[4]/point[0]),
        token_saving=float(1-point[4]/point[3]),token_ci95=np.quantile(1-draws[:,4]/draws[:,3],[.025,.975]).tolist(),
        measured_original_seconds=float(point[5]/point[0]),
        measured_hybrid_components_seconds=float((point[6]+sum(details['lookup_seconds']))/point[0]),
        wall_saving_in_partitioned_schedule=float(1-(point[6]+sum(details['lookup_seconds']))/point[5]),
        index_setup_seconds=details['index_setup_seconds'],lookup_seconds=details['lookup_seconds'],
        cost_forecast=cost.measures(expected,actual),
        model=manifest['model'],registration_sha256=digest(REG))
    previous.atomic(OUTPUT/'AUDIT.json',data)
    print(json.dumps(data,indent=2))


def run():
    plan=verify_inputs(REG,digest(REG))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan)
        audit(plan)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().mode]()
