"""Read-only audit of the registered, independently executed budget interventions.

A Git commit containing the model, test plan and pre-outcome policy decisions
is mandatory. Raw files are never rewritten. CPU refitting uses the exact
archived trainer, rather than whatever trainer happens to be current today.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess

from scripts.audit_compare_study import audit_collection, digest, require
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.budget_gain import BUDGETS, OLD_SOURCES
from scripts.budget_trial import choices
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

CORE_SHA='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7'


def audit_collection_budget(directory, purpose):
    root=Path(directory);m=json.loads((root/'manifest.json').read_text())
    require(m['purpose']==purpose and m['status']=='complete','Wrong purpose or incomplete budget collection')
    require(m['fixture_only'] is False and m['source_sha256']==CORE_SHA,'Fixture or changed inference package')
    require(m['graders']==['numeric_v2'] and m['verification_protocol']==2,'Frozen grading protocol changed')
    require(m['budget_levels']==list(BUDGETS),'Budget grid changed')
    require(m['settings']['checkpoints']==[256] and m['settings']['remaining_tokens']==5632 and
            m['settings']['step_tokens']==1536 and m['settings']['repeats']==2 and
            m['settings']['actions']==['STOP','CONTINUE'] and
            m['run_config']['answer_budget']==4096,'Frozen intervention protocol changed')
    require(m['model']['backend']=='vllm' and m['model']['prefix_caching'] is False,'Backend or cache protocol changed')
    require(m['timing_scope']==('single_request_solo_no_prefix_cache' if purpose=='budget_evaluate'
                              else 'training_batch_context'),'Incorrect latency scope')
    require(m['dataset']['split']==('test' if purpose=='budget_evaluate' else 'train'),'Official split changed')
    items=read_jsonl(root/'states.jsonl');rows=read_jsonl(root/'rollouts.jsonl')
    require(not read_jsonl(root/'errors.jsonl'),'Checkpoint errors present')
    indexed={r['state_id']:r for r in items}
    require(len(indexed)==len(items)==len(set(m['dataset']['ids'])),'Duplicate or missing state')
    require([r['state']['problem_id'] for r in items]==m['dataset']['ids'],'Ordered dataset membership mismatch')
    expected=set()
    for item in items:
        state=State.from_dict(item['state'])
        require(item['fixture_only'] is False and state.id==item['state_id'],'State token identity mismatch')
        require(state.remaining==5632 and state.prefix_seed==42 and 0<len(state.reasoning)<=256,'Checkpoint budget/seed changed')
        require(state.finish_reason in ('length','think_end'),'Invalid reasoning checkpoint')
        require(all(math.isfinite(v) and v>=0 for v in (state.prefix_s,state.prefix_wall_s)),'Invalid checkpoint timings')
        available=list(BUDGETS) if state.finish_reason=='length' else [0]
        require(available==item['available_budgets'],'Budget eligibility mismatch')
        expected.update((state.id,b,r) for b in available for r in range(2))
    seen=set()
    for row in rows:
        key=row['state_id'],row['budget'],row['repeat']
        require(key in expected and key not in seen,'Duplicate or unexpected budget rollout');seen.add(key)
        state=State.from_dict(indexed[row['state_id']]['state']);cost=row['cost'];b=row['budget']
        require(row['problem_id']==state.problem_id and row['fixture_only'] is False,'Rollout identity changed')
        require(row['seed']==derived_seed(state.prefix_seed,state.id,f"rollout:{row['repeat']}"),'Paired rollout seed changed')
        require(row['action']==('CONTINUE' if b else 'STOP'),'Action/budget mismatch')
        require(cost['complete'] and row['status'] in ('ok','invalid_answer','premature_eos') and
                type(row['correct']) is bool and row['error'] is None,'Incomplete or ungraded rollout')
        require(row['verification'] is None and cost['tool_calls']==0 and cost['tool_s']==0,'Unregistered verification call')
        require(row['timing_scope']==m['timing_scope'],'Mixed timing scope')
        require(all(type(cost[k]) in (float,int) and math.isfinite(cost[k]) and cost[k]>=0
                    for k in ('generated_tokens','input_tokens_submitted','inference_calls','inference_s','solver_s')),
                'Nonfinite or negative cost')
        prefix=list(state.prompt+state.reasoning);cont=row['continuation'];answer=row['answer']
        if b:
            require(cont is not None,'Missing continuation')
            # Schema1 execute() stores a reference to its prefix list, then +=
            # appends the continuation. The logged field therefore contains the
            # post-continuation prefix. Audit that exact legacy representation;
            # the submitted initial prefix is reconstructed from State tokens.
            require(row['intervention_prefix_token_ids']==prefix+cont['token_ids'],'Counterfactual prefix changed')
            require(len(cont['token_ids'])<=b,'Continuation exceeded budget')
        else:require(cont is None,'STOP generated a continuation')
        generated=(len(cont['token_ids']) if cont else 0)+(len(answer['token_ids']) if answer else 0)
        submitted=len(prefix) if cont else 0
        if answer:
            require(len(answer['token_ids'])<=4096,'Final answer allowance changed')
            submitted+=len(prefix)+(len(cont['token_ids']) if cont else 0)+len(row['finalization_token_ids'])
        else:require(row['status']=='premature_eos' and cont['finish_reason']=='eos' and not row['correct'],
                     'Missing final answer not retained as failure')
        require(cost['generated_tokens']==generated and cost['input_tokens_submitted']==submitted and
                cost['inference_calls']==int(cont is not None)+int(answer is not None),'Raw token/call ledger mismatch')
        require(abs(cost['inference_s']-sum(g['elapsed_s'] for g in (cont,answer) if g))<1e-7,'Generation timing ledger mismatch')
    require(seen==expected,'Missing paired budget rollouts')
    require(m['counts']==dict(states=len(items),rollouts=len(rows),checkpoint_errors=0,rollout_errors=0),
            'Final manifest counts mismatch')
    report={'questions':len(items),'rollouts':len(rows),
        'sha256':{n:digest(root/n) for n in ('manifest.json','states.jsonl','rollouts.jsonl','errors.jsonl')},
        'statuses':dict(Counter(r['status'] for r in rows)),
        'generated_tokens_including_prefix':sum(len(i['state']['reasoning']) for i in items)+sum(r['cost']['generated_tokens'] for r in rows),
        'naturally_finished_checkpoints':sum(i['available_budgets']==[0] for i in items),
        'answer_finish_reasons':dict(Counter(r['answer']['finish_reason'] for r in rows if r['answer'])),
        'answer_tokens_max':max((len(r['answer']['token_ids']) for r in rows if r['answer']),default=0),
        'all_expected_pairs_present':True,'exact_paired_prefixes_and_seeds':True,
        'schema1_prefix_log_note':'intervention_prefix_token_ids aliases the mutable list and includes the continuation; original prefix reconstructed from State and verified against the input-token ledger. Raw files unchanged.'}
    return m,items,rows,report


def require_committed_files(paths,commit):
    repository=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],text=True).strip())
    sealed={}
    for path in map(Path,paths):
        relative=path.resolve().relative_to(repository).as_posix()
        committed=subprocess.check_output(['git','show',f'{commit}:{relative}'])
        require(committed==path.read_bytes(),f'Pre-unblinding Git seal differs: {relative}')
        sealed[relative]=hashlib.sha256(committed).hexdigest()
    return sealed


def audit(root,trainer_path,seal_commit,official_train,official_test,additional=None,
          recovery_origin=None,recovery_segments=None):
    import pyarrow.parquet as pq
    root=Path(root);trainer_path=Path(trainer_path)
    trial_path=root.parent/'trial_source.py';commit_path=root.parent/'EXECUTED_SOURCE_COMMIT'
    executed_commit=commit_path.read_text().strip()
    source=hashlib.sha256()
    for package in ('voc_controller','voc_baseline'):
        for path in sorted(Path(package).glob('*.py')):source.update(path.name.encode()+path.read_bytes())
    require(source.hexdigest()==CORE_SHA,'Local CPU inference/helper source differs from frozen core')
    model_paths=[root/'controller.json']+([root/'budget-blind.json'] if (root/'budget-blind.json').exists() else [])
    selection_paths=[root/(p.stem+'-selection.json') for p in model_paths]
    seals=require_committed_files([*model_paths,*selection_paths,root/'controller-registry.json',root/'frozen-evaluation-plan.json',
        root/'test-config.json',root/'test-data.json',root/'test-data.jsonl',root/'evaluation/states.jsonl',
        trainer_path,trial_path,commit_path],seal_commit)
    for path,original in ((trainer_path,'scripts/budget_gain.py'),(trial_path,'scripts/budget_trial.py')):
        require(path.read_bytes()==subprocess.check_output(['git','show',f'{executed_commit}:{original}']),
                'Source snapshot differs from recorded executed Git commit')
    plan=json.loads((root/'frozen-evaluation-plan.json').read_text())
    registry=json.loads((root/'controller-registry.json').read_text())
    require(registry['test_outcomes_used'] is False and plan['primary_price']==.1,'Test-dependent selection or changed primary weight')
    require(plan.get('budget_levels',plan.get('budgets'))==list(BUDGETS) and
            plan['answer_budget']==4096 and plan['repeats']==2,'Frozen plan intervention grid changed')
    require(plan['test_data_sha256']==digest(root/'test-data.jsonl') and
            plan['test_config_sha256']==digest(root/'test-config.json') and
            plan['test_data_config_sha256']==digest(root/'test-data.json'),'Frozen test config/data seal changed')
    committed_models={p.name:digest(p) for p in model_paths}
    require(plan.get('models',{'controller.json':plan.get('controller_sha256')})==committed_models and
            registry.get('models',{'controller.json':registry.get('controller_sha256')})==committed_models,'Frozen model seal changed')
    completed=json.loads((root/'completed.json').read_text())
    require(completed['status']=='complete' and completed['pilot_performed'] and
            completed['test_questions']==plan['test_questions'],'Run failed or test was skipped')
    recovery=None
    if (root/'RECOVERY.json').exists():
        require(recovery_origin and recovery_segments and completed.get('derived_composite') is True,
                'A recovered composite needs explicit immutable origin and segments')
        from scripts.audit_budget_recovery import verify
        recovery=verify(root,recovery_origin,recovery_segments,seal_commit)
        require(recovery['original_actor_commit']==executed_commit,'Recovery origin source changed')
    else:
        require(not recovery_origin and not recovery_segments,'Recovery inputs supplied for an ordinary run')
        require((root/'exit_code.txt').read_text().strip()=='0','Nonzero guest exit')
        phases=[json.loads(p.read_text()) for p in root.glob('*-phase.json')]
        require(phases and all(p['exit_code']==0 for p in phases),'Failed protected phase')
    pinned=json.loads(Path('examples/cohorts/budget-large-20261109/manifest.json').read_text())['official_parquet_sha256']
    require({'train':digest(official_train),'test':digest(official_test)}==pinned,'Official pinned parquet bytes changed')
    official={k:pq.read_table(p).to_pylist() for k,p in [('train',official_train),('test',official_test)]}
    m,items,rows,report=audit_collection_budget(root/'evaluation','budget_evaluate')
    require(m['git_commit']==(recovery['recovery_commits'][-1] if recovery else executed_commit),
            'Recorded evaluation source commit changed')
    require(m['frozen_controller_sha256']==committed_models['controller.json'],'Evaluation controller mismatch')
    if len(model_paths)==2:require(m['frozen_blind_sha256']==committed_models['budget-blind.json'],'Evaluation ablation mismatch')
    ids=[r['id'] for r in read_jsonl(root/'test-data.jsonl')]
    require(ids==plan['planned_ids_before_seed42_shuffle'],'Frozen cohort order changed')
    bank=Path('examples/cohorts/budget-large-20261109/test200.jsonl' if len(model_paths)==2
              else 'examples/cohorts/budget-sweep-20261109/reserved-test50.jsonl')
    offset=plan.get('bank_offset',0)
    if offset:
        parent=Path('artifacts/budget-large-20261109/run/frozen-evaluation-plan.json')
        parent_plan=json.loads(parent.read_text())
        require(len(model_paths)==2 and offset==150 and plan['test_questions']==50 and
                plan['parent_primary_questions']==parent_plan['test_questions']==150 and
                plan['role']=='preplanned-budget-supplementary-tail50' and
                plan['training_reused_without_refitting'] is True and
                plan['primary_scores_read'] is False,'Unregistered supplementary offset')
        require(plan['parent_models']==committed_models==parent_plan['models'] and
                plan['parent_plan_sha256']==digest(parent),'Supplement changed its parent model or plan')
    require(ids==[r['id'] for r in read_jsonl(bank)][offset:offset+plan['test_questions']],
            'Test differs from registered bank slice')
    if len(model_paths)==2:require(plan['bank_sha256']==digest(bank),'Registered test bank changed')
    random.Random(42).shuffle(ids)
    require(ids==m['dataset']['ids'] and m['dataset']['sha256']==plan['test_data_sha256'] and
            len(items)==plan['test_questions'],'Frozen test membership changed')
    report['grades_reproduced']=check_grades(items,rows,official,'numeric_v2')
    training_root=root/('training100' if len(model_paths)==2 else 'training20')
    training=[];questions=set()
    for directory in [*map(Path,OLD_SOURCES),training_root,*([Path(additional)] if additional else [])]:
        if directory in map(Path,OLD_SOURCES):tm,ti,tr,ta=audit_collection(directory,'collect')
        else:
            tm,ti,tr,ta=audit_collection_budget(directory,'budget_train')
            cohort=Path('examples/cohorts/budget-large-20261109/train100.jsonl' if directory.name=='training100'
                        else 'examples/cohorts/budget-sweep-20261109/train20.jsonl')
            expected_ids=[r['id'] for r in read_jsonl(cohort)];random.Random(42).shuffle(expected_ids)
            require(tm['dataset']['sha256']==digest(cohort) and tm['dataset']['ids']==expected_ids,
                    'Training differs from registered cohort')
        require(tm['source_sha256']==CORE_SHA and tm['graders']==['numeric_v2'],'Training inference/grading changed')
        for k in ('model_id','resolved_revision','chat_template_sha256','dtype'):
            require(tm['model'][k]==m['model'][k],'Solver differs between train and test')
        require(tm['run_config']['sampling']==m['run_config']['sampling'],'Sampling differs between train and test')
        ta['grades_reproduced']=check_grades(ti,tr,official,'numeric_v2');training.append(ta)
        keys={' '.join(i['state']['question'].split()) for i in ti}
        require(len(keys)==len(ti) and not keys&questions,'Duplicate training questions');questions.update(keys)
    require(not questions&{' '.join(i['state']['question'].split()) for i in items},'Train/test question overlap')
    spec=importlib.util.spec_from_file_location('frozen_budget_audit_trainer',trainer_path)
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    maximum=0.;models=[]
    for path in model_paths:
        model=json.loads(path.read_text())
        require(model['solver_model']==m['model'],'Frozen inference backend settings or versions changed')
        require(model['source_sha256']==digest(trainer_path),'Executed trainer snapshot changed')
        if len(model_paths)==2:
            reproduced,selection=frozen.train(training_root,additional,budget_aware=path.name=='controller.json')
            selection_path=root/(path.stem+'-selection.json')
        else:reproduced,selection=frozen.train(training_root);selection_path=root/'controller-selection.json'
        maximum=max(maximum,max_numeric_difference(model,reproduced),
                    max_numeric_difference(json.loads(selection_path.read_text()),selection))
        require(set(model['training_questions'])==questions,'Model training membership changed');models.append(model)
    decisions=0
    for item in items:
        regenerated=choices(models[0],State.from_dict(item['state']),item['available_budgets'],models[1] if len(models)==2 else None)
        require(set(regenerated)==set(item['policies']),'Frozen policy suite changed')
        for name,choice in regenerated.items():
            saved=item['policies'][name]
            require(math.isfinite(saved['controller_s']) and saved['controller_s']>=0,'Invalid controller timing')
            # JSON roundtrip canonicalizes integer keys in budget prediction maps.
            regenerated_value=json.loads(json.dumps({k:v for k,v in choice.items() if k!='controller_s'}))
            saved_value={k:v for k,v in saved.items() if k!='controller_s'}
            maximum=max(maximum,max_numeric_difference(regenerated_value,saved_value));decisions+=1
    require(maximum<=1e-8,'Frozen CPU model or saved policy decision failed reproduction')
    return {'status':'passed','test':report,'training':training,'training_questions':len(questions),
        'models_reproduced':len(models),'saved_decisions_reproduced':decisions,'maximum_numeric_difference':maximum,
        'train_test_questions_disjoint':True,'all_failed_answers_retained':True,'raw_files_rewritten':False,
        'pre_unblinding_commit':seal_commit,'committed_file_sha256':seals,'model_sha256':committed_models,
        'official_parquet_sha256':{'train':digest(official_train),'test':digest(official_test)},
        'audit_source_sha256':digest(__file__),'test_role':plan['role'],**({'recovery':recovery} if recovery else {})}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('study','trainer','seal-commit','official-train','official-test','output'):parser.add_argument('--'+arg,required=True)
    parser.add_argument('--additional-collection');parser.add_argument('--recovery-origin')
    parser.add_argument('--recovery-segment',action='append');args=parser.parse_args()
    report=audit(args.study,args.trainer,args.seal_commit,args.official_train,args.official_test,args.additional_collection,
                 args.recovery_origin,args.recovery_segment)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','training_questions','saved_decisions_reproduced','maximum_numeric_difference')}))


if __name__=='__main__':main()
