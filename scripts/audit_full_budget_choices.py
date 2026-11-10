"""Audit sealed secondary choices without opening any B/C outcome file."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess

from scripts.audit_budget_trial import require_committed_files
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import max_numeric_difference
from scripts.profile_full_budget import CORE,secondary_choices
from scripts import budget_trial
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def frozen_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value);return value


def audit(study,models,model_commit,choice_commit,reproduce_training=False):
    study=Path(study);models=Path(models);directory=study/'secondary-full-budget'
    model_files=['controller.json','budget-blind.json','controller-selection.json','budget-blind-selection.json',
        'REGISTRY.json','training_source.py','base_training_source.py','profile_source.py',
        'replay_launcher.sh','TRAINING_CPU_REPRODUCTION.json']
    model_seals=require_committed_files([models/n for n in model_files],model_commit)
    choice_seals=require_committed_files([directory/'manifest.json',directory/'choices.jsonl',
        study/'evaluation/states.jsonl',study/'evaluation/manifest.json',study/'frozen-evaluation-plan.json',study/'controller.json',
        study.parent/'trial_source.py'],choice_commit)
    for snapshot,source in [('training_source.py','scripts/train_full_budget.py'),
                            ('base_training_source.py','scripts/budget_gain.py'),
                            ('profile_source.py','scripts/profile_full_budget.py')]:
        require((models/snapshot).read_bytes()==subprocess.check_output(['git','show',f'{model_commit}:{source}']),
                'Secondary source snapshot changed')
    registry=json.loads((models/'REGISTRY.json').read_text())
    source=hashlib.sha256()
    for package in ('voc_controller','voc_baseline'):
        for path in sorted(Path(package).glob('*.py')):source.update(path.name.encode()+path.read_bytes())
    require(source.hexdigest()==CORE and digest(budget_trial.__file__)==digest(study.parent/'trial_source.py'),
            'Local numerical or choice helper differs from the frozen VM')
    require(registry['replay_launcher_sha256']==digest(models/'replay_launcher.sh'),
            'Isolated replay launcher changed')
    aware=json.loads((models/'controller.json').read_text());blind=json.loads((models/'budget-blind.json').read_text())
    original=json.loads((study/'controller.json').read_text())
    meta=json.loads((directory/'manifest.json').read_text());plan=json.loads((study/'frozen-evaluation-plan.json').read_text())
    m=json.loads((study/'evaluation/manifest.json').read_text())
    require(m['status']=='complete' and m['purpose']=='budget_evaluate' and m['fixture_only'] is False,
            'Need completed real parent evaluation')
    require(meta['status']=='complete' and meta['purpose']=='full_budget_secondary_choices' and
            meta['fixture_only'] is False and meta['B_or_C_outcome_files_opened'] is False and
            meta['direct_gpu_generation_calls']==0 and meta['may_follow_existing_branch_generation'] is True and
            meta['models_fixed_before_outcome_inspection'] is True and meta['parent_role']==plan['role'],
            'Incomplete replay or incorrect secondary scope')
    require(meta['timing_scope']=='same_vm_cpu_dispatch_replay' and meta['environment']['cpu_count']==4 and
            meta['environment']['machine']=='x86_64' and meta['environment']['python']==m['python'],
            'Dispatch timing did not use the frozen VM environment')
    require(meta['profile_source_sha256']==digest(models/'profile_source.py')==registry['profile_source_sha256'] and
            meta['base_training_sha256']==digest(models/'base_training_source.py')==registry['base_training_sha256'] and
            meta['choice_helper_sha256']==digest(study.parent/'trial_source.py') and
            meta['inference_core_sha256']==m['source_sha256']==CORE,'Secondary numerical/source protocol changed')
    expected_models={'aware':digest(models/'controller.json'),'blind':digest(models/'budget-blind.json')}
    require(meta['model_sha256']==expected_models and registry['models']==
            {'controller.json':expected_models['aware'],'budget-blind.json':expected_models['blind']},'Frozen secondary model changed')
    require(registry['B_or_C_test_outcomes_inspected'] is False and registry['pilotA_test_informed_design'] is True,
            'Wrong model-design provenance')
    require(meta['parent_plan_sha256']==digest(study/'frozen-evaluation-plan.json') and
            meta['states_sha256']==digest(study/'evaluation/states.jsonl') and
            meta['choices_sha256']==digest(directory/'choices.jsonl'),'Secondary prefix/choice/plan seal mismatch')
    proof=json.loads((models/'TRAINING_CPU_REPRODUCTION.json').read_text())
    require(proof['status']=='passed' and proof['B_or_C_test_outcomes_used'] is False and
            proof['maximum_numeric_difference']<=1e-8,'Training reproduction proof failed')
    for model in (aware,blind):
        require(model['input_sha256']==registry['input_sha256']==original['input_sha256'] and
                set(model['training_questions'])==set(original['training_questions']) and len(model['training_questions'])==320,
                'Secondary did not reuse identical training groups/labels')
        require(model['solver_model']==original['solver_model']==m['model'] and
                model['sampling']==original['sampling']==m['run_config']['sampling'],'Frozen solver/sampling changed')
        require(model['source_sha256']==digest(models/'training_source.py') and
                model['base_training_sha256']==digest(models/'base_training_source.py') and
                model['B_or_C_test_outcomes_used'] is False,'Secondary training source or scope changed')
    maximum=0.
    if reproduce_training:
        trainer=frozen_module('audited_full_budget_trainer',models/'training_source.py')
        base=frozen_module('audited_full_budget_base',models/'base_training_source.py')
        for name,flag in [('controller',True),('budget-blind',False)]:
            saved=json.loads((models/(name+'.json')).read_text());selected=json.loads((models/(name+'-selection.json')).read_text())
            reproduced,selection=trainer.train('artifacts/budget-large-20261109/run/training100',
                'artifacts/budget-sweep-20261109/run/training20',flag,base)
            maximum=max(maximum,max_numeric_difference(saved,reproduced),max_numeric_difference(selected,selection))
    items=read_jsonl(study/'evaluation/states.jsonl');rows=read_jsonl(directory/'choices.jsonl')
    require(len(items)==len(rows)==meta['questions']==meta['expected_questions']==plan['test_questions'] and
            meta['policy_count']==52 and meta['saved_decisions']==52*len(items),'Incomplete secondary question/policy coverage')
    keys=set();decisions=0
    for item,row in zip(items,rows):
        state=State.from_dict(item['state'])
        require(row['state_id']==item['state_id']==state.id and row['problem_id']==state.problem_id and
                row['fixture_only'] is False and state.id not in keys,'Changed, duplicate or reordered secondary prefix')
        keys.add(state.id)
        require(not set(row['policies'])&set(item['policies']),'Secondary overwrote original policy names')
        regenerated=secondary_choices(aware,blind,state,item['available_budgets'])
        require(set(regenerated)==set(row['policies']),'Secondary policy grid changed')
        for name,value in regenerated.items():
            saved=row['policies'][name];seconds=saved['controller_s']
            require(math.isfinite(seconds) and seconds>=0,'Invalid same-VM controller timing')
            require(saved['budget'] in item['available_budgets'] and saved['budget']<=saved['cap'],'Invalid secondary budget choice')
            expected=json.loads(json.dumps({k:v for k,v in value.items() if k!='controller_s'}))
            actual={k:v for k,v in saved.items() if k!='controller_s'}
            maximum=max(maximum,max_numeric_difference(expected,actual));decisions+=1
    require(maximum<=1e-8,'Secondary CPU refit or saved decisions differ beyond tolerance')
    return {'status':'passed','questions':len(items),'saved_decisions_reproduced':decisions,
        'maximum_numeric_difference':maximum,'models_sha256':expected_models,
        'model_registry_sha256':digest(models/'REGISTRY.json'),'model_seal_commit':model_commit,'choice_seal_commit':choice_commit,
        'input_sha256':{'states':digest(study/'evaluation/states.jsonl'),'choices':digest(directory/'choices.jsonl'),
                        'profile_manifest':digest(directory/'manifest.json'),'parent_plan':digest(study/'frozen-evaluation-plan.json')},
        'B_or_C_outcome_files_read':False,'raw_files_rewritten':False,'parent_role':plan['role'],
        'timing_scope':meta['timing_scope'],'profile_environment':meta['environment'],
        'committed_model_files_sha256':model_seals,'committed_choice_files_sha256':choice_seals,
        'training_refit_repeated':reproduce_training,'audit_source_sha256':digest(__file__),
        'note':'PilotA-informed secondary offline replay before B/C outcome inspection; original primary endpoints unchanged.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','models','model-commit','choice-commit','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--reproduce-training',action='store_true');args=parser.parse_args()
    report=audit(args.study,args.models,args.model_commit,args.choice_commit,args.reproduce_training)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','questions','saved_decisions_reproduced','maximum_numeric_difference')}))


if __name__=='__main__':main()
