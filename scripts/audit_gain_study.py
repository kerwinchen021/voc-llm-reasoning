"""Read-only provenance, grading and saved-decision audit for a completed study.

No fitting, action selection changes or raw-file rewrites. Pinned official
GSM8K parquet files are required so the audit does not trust copied gold alone.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path

from scripts.audit_compare_study import audit_collection, digest, require
from voc_baseline.grading import grade_answer
from voc_controller.meta import descriptor
from voc_controller.model import load_controller
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def max_numeric_difference(left, right):
    """Require identical semantic structure, tolerate only floating roundoff."""
    if isinstance(left, dict) and isinstance(right, dict):
        require(left.keys()==right.keys(), 'Prediction fields changed')
        return max((max_numeric_difference(left[k],right[k]) for k in left), default=0.)
    if isinstance(left, list) and isinstance(right, list):
        require(len(left)==len(right), 'Prediction dimensions changed')
        return max((max_numeric_difference(a,b) for a,b in zip(left,right)), default=0.)
    if type(left) in (int,float) and type(right) in (int,float):
        require(math.isfinite(left) and math.isfinite(right), 'Nonfinite prediction')
        return abs(left-right)
    require(left==right, 'Prediction semantics changed')
    return 0.


def check_grades(items, rows, official, grader):
    gold={}
    for item in items:
        state=item['state']; source,split,index=state['problem_id'].split(':')
        require(source=='gsm8k', 'Expected GSM8K problem ID')
        reference=official[split][int(index)]
        require(reference['question']==state['question'], 'Official snapshot question mismatch')
        require('####' in reference['answer'], 'Official gold delimiter missing')
        gold[state['problem_id']]=reference['answer'].rsplit('####',1)[1].strip()
    for row in rows:
        if row['answer'] is None:
            require(row['status']=='premature_eos' and row['correct'] is False, 'Missing final answer')
        else:
            reproduced=asdict(grade_answer(row['answer']['text'],gold[row['problem_id']],grader))
            require(reproduced=={k:row[k] for k in reproduced}, 'Frozen grading did not reproduce')
        answer=row['answer']; continuation=row['continuation']
        expected=(len(answer['token_ids']) if answer else 0)+(len(continuation['token_ids']) if continuation else 0)
        require(expected==row['cost']['generated_tokens'], 'Generated-token ledger mismatch')
    return len(rows)


def audit(study, training, train_parquet, test_parquet, expected_source_sha256):
    import pyarrow.parquet as pq
    root=Path(study)
    completed=json.loads((root/'completed.json').read_text())
    require(completed['status']=='complete', 'Study did not finish')
    require((root/'exit_code.txt').read_text().strip()=='0', 'Nonzero guest exit')
    frozen=json.loads((root/'frozen_policy_registry.json').read_text())
    registry=json.loads((root/'models/registry.json').read_text())
    require(frozen['models']==registry['models'], 'Model registry changed after freeze')
    require(frozen['test_outcomes_used_for_selection'] is False and registry['test_outcomes_used'] is False,
            'Test-based fitting declared')
    require(frozen['test_config_sha256']==digest(root/'test-config.json') and
            frozen['test_data_config_sha256']==digest(root/'test-data.json'), 'Frozen test config changed')
    official={split:pq.read_table(path).to_pylist() for split,path in
              (('train',train_parquet),('test',test_parquet))}
    manifest,items,rows,test_report=audit_collection(root/'comparison','compare')
    require(manifest['graders']==['numeric_v2'], 'Primary grader changed')
    require(manifest['source_sha256']==expected_source_sha256, 'Executed package source changed')
    require(manifest['model']['backend']==completed['backend'], 'Chosen backend changed')
    if completed['backend']=='vllm':
        require(manifest['model']['prefix_caching'] is False, 'Cached evaluation timing')
        require('batch_sizes' not in manifest, 'Batched timing cannot be used as solo latency')
    require(len(items)==frozen['test_questions']==completed['test_questions'], 'Frozen test size changed')
    if frozen.get('supplementary'):
        require(digest(root/'supplementary-data.jsonl')==frozen['supplementary_data_sha256']==manifest['dataset']['sha256'],
                'Supplementary data file seal mismatch')
        require(set(manifest['dataset']['ids'])==set(frozen['planned_test_ids']), 'Supplementary membership changed')
    test_report['grades_reproduced']=check_grades(items,rows,official,'numeric_v2')
    test_questions={' '.join(r['state']['question'].split()) for r in items}
    training_questions=set();training_reports=[]
    for source_number,source in enumerate(training):
        m,states,outcomes,report=audit_collection(source,'collect')
        for key in ('model_id','resolved_revision','chat_template_sha256','dtype'):
            require(m['model'][key]==manifest['model'][key], 'Frozen solver protocol differs between train and test')
        grades=m.get('graders',['numeric'])
        require(len(grades)==1, 'Mixed grading in training source')
        report['grades_reproduced']=check_grades(states,outcomes,official,grades[0])
        questions={' '.join(r['state']['question'].split()) for r in states}
        require(not questions & (test_questions|training_questions), 'Train/test or train/train overlap')
        training_questions.update(questions)
        for key,sha in report['sha256'].items():
            require(registry['input_sha256'][f'source{source_number}:{key}']==sha, 'Training source seal mismatch')
        training_reports.append(report)
    require(len(training_questions)==registry['total_unique_questions'], 'Training membership count changed')
    models={}
    for filename,sha in frozen['models'].items():
        path=root/'models'/filename
        require(digest(path)==sha, 'Frozen model bytes changed')
        model=load_controller(json.loads(path.read_text()))
        name=model.artifact['policy_name']
        require(name not in models, 'Duplicate model name')
        models[name]=model
        require(manifest['frozen_models'][name]['sha256']==sha, 'Test model seal mismatch')
        forbidden=set(model.artifact['training_questions']+model.artifact['validation_questions'])
        require(not forbidden & test_questions, 'Frozen artifact overlaps test questions')
    require(set(manifest['frozen_models'])==set(models)|{'SelfAssess_lambda_0.1'}, 'Unexpected policy membership')
    require(manifest['frozen_models']['SelfAssess_lambda_0.1']==descriptor(), 'Self-assessment protocol changed')
    maximum=0.;decisions=0
    for item in items:
        state=State.from_dict(item['state'])
        for name,model in models.items():
            action,predictions=model.choose(state,item['eligible'],conservative=True)
            saved=item['policies'][name]
            require(action==saved['action'], 'Saved frozen decision did not reproduce')
            maximum=max(maximum,max_numeric_difference(predictions,saved['predictions']))
            require(maximum<=1e-10, 'Saved prediction numerical difference exceeds tolerance')
            decisions+=1
    self_assess=[r['policies']['SelfAssess_lambda_0.1'] for r in items]
    overhead=sum(r['overhead']['generated_tokens'] for r in self_assess)
    verification=defaultdict(list)
    by_state=defaultdict(lambda:defaultdict(list))
    for row in rows:
        by_state[row['state_id']][row['action']].append(row)
    for item in items:
        paired=by_state[item['state_id']]
        if 'VERIFY' not in paired: continue
        valid_values={r['verification']['valid'] for r in paired['VERIFY']}
        require(len(valid_values)==1, 'Verification result changed for an identical prefix')
        key='true_claim' if valid_values=={True} else 'false_claim'
        verification[key].append({'continue':sum(r['correct'] for r in paired['CONTINUE'])/len(paired['CONTINUE']),
                                  'verify':sum(r['correct'] for r in paired['VERIFY'])/len(paired['VERIFY'])})
    return {'all_checks_passed':True,'source_sha256':expected_source_sha256,
        'audit_source_sha256':digest(__file__), 'completed':completed,'test':test_report,'training':training_reports,
        'train_test_questions_disjoint':True,'frozen_model_and_config_seals_match':True,
        'saved_decisions_reproduced':decisions,'max_prediction_numeric_difference':maximum,
        'test_experiment_generated_tokens_including_meta':test_report['generated_tokens_including_prefix']+overhead,
        'self_assessment':{'valid_outputs':sum(r['meta']['valid_action_output'] for r in self_assess),
            'fallbacks':sum(not r['meta']['valid_action_output'] for r in self_assess),
            'additional_generated_tokens':overhead,'finish_reasons':dict(Counter(r['meta']['finish_reason'] for r in self_assess))},
        'verification_by_visible_claim_truth':{key:{'questions':len(values),
            'continue_accuracy':sum(v['continue'] for v in values)/len(values),
            'verify_accuracy':sum(v['verify'] for v in values)/len(values)} for key,values in verification.items()},
        'official_parquet_sha256':{'train':digest(train_parquet),'test':digest(test_parquet)},
        'raw_files_rewritten':False,
        'note':'Integrity and descriptive diagnostics only; no test-label fitting. Training batch timings are not deployment latency.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True)
    parser.add_argument('--training',required=True,nargs='+')
    parser.add_argument('--train-parquet',required=True)
    parser.add_argument('--test-parquet',required=True)
    parser.add_argument('--expected-source-sha256',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=audit(args.study,args.training,args.train_parquet,args.test_parquet,args.expected_source_sha256)
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'all_checks_passed':True,'saved_decisions_reproduced':report['saved_decisions_reproduced']}))


if __name__=='__main__':main()
