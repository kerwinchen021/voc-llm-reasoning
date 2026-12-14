"""Audit development-only Crossfit artifacts without reading any test outcome.

Check official gold, complete paired collections, fold membership, shared
deployment heads, and CPU reproduction of all models and outer-CV decisions.
Reproduction tolerates floating roundoff; action/configuration changes fail.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile

from scripts.audit_compare_study import audit_collection, digest, require
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.train_crossfit_controller import PRIMARY, question_folds, train
from voc_controller.train_gain import PENALTIES, load_training


def check_folds(items, report, choices):
    ids=[r['state_id'] for r in items]
    require(len(set(ids))==len(ids), 'Duplicate development state')
    folds=question_folds(items,5,'outer')
    require(report['questions']==len(ids) and len(report['outer_folds'])==5,
            'Development question/fold count mismatch')
    require(len(choices)==len(ids)*len(PENALTIES), 'Incomplete outer-CV price rows')
    observed={}
    for row in choices:
        key=(row['state_id'],row['penalty'])
        require(key not in observed,'Duplicate outer-CV state/price row')
        observed[key]=row
    for n,held in enumerate(folds):
        held_ids={ids[i] for i in held}; fitting=set(ids)-held_ids
        saved=report['outer_folds'][n]
        require(saved['fold']==n and set(saved['held_ids'])==held_ids and
                set(saved['fit_ids'])==fitting,'Outer fold is not a disjoint frozen partition')
        for key in held_ids:
            for price in PENALTIES:
                require((key,price) in observed and observed[key,price]['outer_fold']==n,
                        'Missing or wrong outer held-out decision')
    return len(choices)


def audit(sources, artifacts, official_train, expected_source):
    import pyarrow.parquet as pq
    root=Path(artifacts)
    registry=json.loads((root/'registry.json').read_text())
    report=json.loads((root/'nested-cv.json').read_text())
    require(not registry['test_outcomes_used'] and not report['test_outcomes_used'],
            'Training claims test-dependent fitting')
    require(registry['source_sha256']==report['source_sha256']==
            digest(Path(__file__).with_name('train_crossfit_controller.py')),
            'Executed trainer source differs from CPU reproduction source')
    official={'train':pq.read_table(official_train).to_pylist()}
    collections=[]
    for source in sources:
        manifest,states,rows,proof=audit_collection(source,'collect')
        require(manifest['source_sha256']==expected_source,'Executed inference package changed')
        require(manifest['graders']==['numeric_v2'],'Development grader changed')
        require(all(r['state']['problem_id'].startswith('gsm8k:train:') for r in states),
                'Official test item in development collection')
        proof['grades_reproduced']=check_grades(states,rows,official,'numeric_v2')
        collections.append(proof)
    items,_,hashes=load_training(sources)
    require(hashes==registry['input_sha256']==report['input_sha256'], 'Training input seals changed')
    require(registry['total_unique_questions']==len(items),'Development membership mismatch')
    choices=[json.loads(line) for line in (root/'outer-cv-choices.jsonl').read_text().splitlines()]
    count=check_folds(items,report,choices)
    model_names=registry['model_paths']
    require(len(model_names)==len(PENALTIES) and set(model_names)==set(registry['models']),
            'Incomplete deployment price suite')
    shared=None
    for name,price in zip(model_names,PENALTIES):
        path=root/name;require(digest(path)==registry['models'][name],'Model bytes changed')
        model=json.loads(path.read_text())
        require(model['penalty']==price and model['fallback']=='CONTINUE' and
                model['risk_width_scope']=='relative_success_score_penalty_not_utility_interval',
                'Wrong price, fallback or penalty interpretation')
        current={k:model[k] for k in ('encoder','heads','risk_width','risk_multiplier')}
        if shared is None:shared=current
        else:require(current==shared,'Heads or success penalties differ across prices')
        require(set(model['training_questions'])=={' '.join(r['state']['question'].split()) for r in items}
                and not model['validation_questions'],'Final full-pool fit membership changed')
    maximum=0.
    with tempfile.TemporaryDirectory(prefix='voc-crossfit-audit-') as temporary:
        reproduced=Path(temporary)/'fit'
        with contextlib.redirect_stdout(io.StringIO()):train(sources,reproduced)
        for name in model_names:
            maximum=max(maximum,max_numeric_difference(json.loads((root/name).read_text()),
                                                        json.loads((reproduced/name).read_text())))
        for name in ('nested-cv.json','selection.json'):
            maximum=max(maximum,max_numeric_difference(json.loads((root/name).read_text()),
                                                        json.loads((reproduced/name).read_text())))
        regenerated=[json.loads(line) for line in (reproduced/'outer-cv-choices.jsonl').read_text().splitlines()]
        maximum=max(maximum,max_numeric_difference(choices,regenerated))
    require(maximum<=1e-9,'CPU reproduction differs beyond floating roundoff')
    return {'status':'passed','role':'training-development-only','independent_test_outcomes_read':False,
        'questions':len(items),'collections':collections,'models_reproduced':len(model_names),
        'nested_cv_choices_reproduced':count,'maximum_numeric_difference':maximum,
        'spending_gate':report['spending_gate'],'primary_penalty':PRIMARY,
        'input_sha256':hashes,'trainer_sha256':registry['source_sha256'],
        'artifact_sha256':{p.name:digest(p) for p in sorted(root.glob('*')) if p.is_file()},
        'audit_source_sha256':digest(__file__),'official_train_parquet_sha256':digest(official_train)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True,nargs='+');parser.add_argument('--artifacts',required=True)
    parser.add_argument('--official-train',required=True);parser.add_argument('--expected-source-sha256',required=True)
    parser.add_argument('--output',required=True);args=parser.parse_args()
    result=audit(args.inputs,args.artifacts,args.official_train,args.expected_source_sha256)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','questions','models_reproduced','nested_cv_choices_reproduced','maximum_numeric_difference')}))


if __name__=='__main__':main()
