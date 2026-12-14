"""Same-VM CPU choice replay from causal prefixes; never open answer/rollout files.

Run beside the unchanged actor, not inside its inference loop. It performs no
LLM calls. The output subdirectory is included by the actor's normal archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np

from scripts import budget_gain,budget_trial
from scripts.audit_compare_study import digest,require
from voc_controller.state import State


CORE='6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7'


def secondary_choices(aware,blind,state,available):
    original=budget_trial.choices(aware,state,available,blind);result={}
    for name,value in original.items():
        for old,new in [('BudgetVoC_','FullBudgetVoC_'),('BudgetBlind_','FullBudgetBlind_'),('Confidence_','FullBudgetConfidence_')]:
            if name.startswith(old):result[new+name[len(old):]]=value;break
    require(len(result)==52,'Incomplete secondary policy grid')
    return result


def profile(states_path,parent_plan,aware_path,blind_path,output,timeout=40000):
    states_path=Path(states_path);parent_plan=Path(parent_plan);output=Path(output)
    aware=json.loads(Path(aware_path).read_text());blind=json.loads(Path(blind_path).read_text())
    parent=json.loads(parent_plan.read_text());original=json.loads((parent_plan.parent/'controller.json').read_text())
    require(aware['budget_aware'] and not blind['budget_aware'],'Wrong secondary model pair')
    require(aware['source_sha256']==blind['source_sha256'] and
            aware['base_training_sha256']==blind['base_training_sha256']==digest(budget_gain.__file__),
            'Frozen secondary/base source mismatch')
    require(aware['B_or_C_test_outcomes_used'] is False and blind['B_or_C_test_outcomes_used'] is False and
            aware['pilotA_test_informed_design'] is True,'Wrong secondary study scope')
    for model in (aware,blind):
        require(model['input_sha256']==original['input_sha256'] and
                set(model['training_questions'])==set(original['training_questions']) and
                len(model['training_questions'])==320,'Secondary training data differ from the sealed320-question pool')
        require(model['solver_model']==original['solver_model'] and model['sampling']==original['sampling'],
                'Secondary solver protocol changed')
    source=hashlib.sha256()
    for package in ('voc_controller','voc_baseline'):
        for path in sorted(Path(package).glob('*.py')):source.update(path.name.encode()+path.read_bytes())
    require(source.hexdigest()==CORE,'Frozen numerical helpers changed')
    planned=list(parent['planned_ids_before_seed42_shuffle']);random.Random(42).shuffle(planned)
    require(len(planned)==parent['test_questions'] and len(planned) in (50,150),'Unexpected secondary cohort')
    forbidden=set(aware['training_questions']);output.mkdir(parents=True,exist_ok=False)
    manifest={'status':'running','purpose':'full_budget_secondary_choices','fixture_only':False,
        'expected_questions':len(planned),'questions':0,'policy_count':52,
        'model_sha256':{'aware':digest(aware_path),'blind':digest(blind_path)},
        'parent_plan_sha256':digest(parent_plan),'base_training_sha256':digest(budget_gain.__file__),
        'choice_helper_sha256':digest(budget_trial.__file__),'inference_core_sha256':CORE,
        'profile_source_sha256':digest(__file__),'B_or_C_outcome_files_opened':False,
        'direct_gpu_generation_calls':0,'timing_scope':'same_vm_cpu_dispatch_replay',
        'may_follow_existing_branch_generation':True,'models_fixed_before_outcome_inspection':True,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'cpu_count':os.cpu_count(),
                       'machine':platform.machine()},'parent_role':parent['role']}
    def write():
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    write();started=time.monotonic();seen=set()
    try:
        while not states_path.exists():
            require(time.monotonic()-started<timeout,'Prefix wait timed out');time.sleep(.25)
        with states_path.open() as source_file,(output/'choices.jsonl').open('x') as target:
            while len(seen)<len(planned):
                require(time.monotonic()-started<timeout,'Prefix replay timed out')
                position=source_file.tell();line=source_file.readline()
                if not line or not line.endswith('\n'):
                    source_file.seek(position);time.sleep(.25);continue
                item=json.loads(line);state=State.from_dict(item['state'])
                require(item['fixture_only'] is False and state.id==item['state_id'] and state.id not in seen,
                        'Fixture, changed or duplicate prefix')
                require(state.problem_id==planned[len(seen)] and state.remaining==5632 and state.prefix_seed==42,
                        'Frozen question order/checkpoint changed')
                require(' '.join(state.question.split()) not in forbidden,'Test/training overlap')
                available=list(budget_gain.BUDGETS) if state.finish_reason=='length' else [0]
                require(available==item['available_budgets'],'Budget eligibility changed')
                selected=secondary_choices(aware,blind,state,available)
                target.write(json.dumps({'state_id':state.id,'problem_id':state.problem_id,'policies':selected,
                                         'fixture_only':False})+'\n');target.flush();seen.add(state.id)
                manifest.update(questions=len(seen),wall_s=time.monotonic()-started);write()
                print(json.dumps({'secondary_prefixes_profiled':len(seen),'expected':len(planned)}),flush=True)
        manifest.update(status='complete',states_sha256=digest(states_path),choices_sha256=digest(output/'choices.jsonl'),
                        saved_decisions=52*len(seen),wall_s=time.monotonic()-started);write()
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}',wall_s=time.monotonic()-started);write();raise
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('states','parent-plan','aware','blind','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--timeout',type=int,default=40000);args=parser.parse_args()
    profile(args.states,args.parent_plan,args.aware,args.blind,args.output,args.timeout)


if __name__=='__main__':main()
