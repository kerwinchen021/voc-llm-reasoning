"""Continue a training-only study with its frozen solver/controller and bank.

Only a prior COMPLETE timing measurement and a runtime-only N=0 decision may
be resumed. No held-out attempt may already exist. Original workflow records
are preserved verbatim in a seal before the first new held-out generation.
The launcher must separately verify the closed and new provider allocations.
"""
from __future__ import annotations

from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path,PurePosixPath

from scripts.audit_compare_study import digest,require
from scripts import run_gain_study as runner
from scripts.run_batch_study import test_size

ROOT=Path('outputs/batch-study-001')
WORKFLOW=('completed.json','TEST_SIZE_LOCK.json','exit_code.txt','finished_at.txt','current_phase.json')
FROZEN_FILES=tuple('scripts/'+n for n in ('measure_batch_voc.py','batch_value.py','continuous_backend.py',
    'semantic_features.py','run_batch_study.py','run_gain_study.py'))
ORCHESTRATION_FILES=('scripts/resume_frozen_batch_study.py','scripts/gcp_resume_batch_vm.sh')


def check_budget(initial,plan,remaining):
    charge=plan['closed_initial_session_rounded_seconds']*plan['closed_initial_session_hourly_guard_usd']/3600
    require(plan['closed_initial_session_rounded_seconds']>0 and plan['closed_initial_session_hourly_guard_usd']>=1
            and abs(plan['prior_planning_usd']-initial['prior_conservative_project_planning_usd']-charge)<1e-8,
            'Prior completed session was omitted or allowance was reset')
    duration=plan['provider_deadline_epoch']-plan['provider_start_epoch'];rate=plan['hourly_guard_usd']
    require(plan['project_total_limit_usd']==45 and plan['allowance_reset'] is False and
            math.isfinite(rate) and rate>=max(1.,plan['verified_full_machine_usd_per_hour']) and duration>0 and
            plan['prior_planning_usd']+duration*rate/3600<=44.75+1e-8,'Provider limit exceeds cumulative allowance')
    require(0<=remaining<=duration-900,'Remaining time exceeds the protected new allocation')


def prepare(root,plan,remaining,workspace=Path('.')):
    root,workspace=Path(root),Path(workspace)
    require(not (root/'test').exists() and not (root/'test-phase.json').exists() and
            not (root/'FROZEN_RESUME.json').exists(),'Never replay an attempted held-out evaluation')
    original={name:(root/name).read_text() for name in WORKFLOW}
    completed=json.loads(original['completed.json']);lock=json.loads(original['TEST_SIZE_LOCK.json'])
    require(completed['status']=='training_only_no_test_allowance' and completed['questions_per_configuration']==0
            and original['exit_code.txt'].strip()=='0','Resume requires a successful training-only closure')
    require(lock==json.loads(json.dumps(test_size(lock['timing16_wall_seconds'],lock['remaining_seconds']))) and lock['questions']==0,
            'Original no-test decision does not reproduce')
    freeze=json.loads((root/'MODEL_FREEZE.json').read_text());controller=root/'model/controller.json'
    require(freeze['any_heldout_generation_started'] is False and digest(controller)==
            freeze['controller_sha256']==completed['controller_sha256']==plan['controller_sha256'],
            'Frozen controller changed')
    require(json.loads((root/'training/manifest.json').read_text())['status']=='complete','Incomplete training')
    timing=json.loads((root/'timing16/manifest.json').read_text())
    require(timing['status']=='complete' and timing['wall_s']==lock['timing16_wall_seconds'],'Timing changed')
    initial=json.loads((root/'study-plan.json').read_text())
    check_budget(initial,plan,remaining)
    require((workspace/'SOURCE_COMMIT').read_text().strip()==plan['frozen_generator_commit'],'Changed generator revision')
    require(set(FROZEN_FILES)<=plan['frozen_file_sha256'].keys() and
            set(ORCHESTRATION_FILES)<=plan['orchestration_file_sha256'].keys(),'Incomplete source seal')
    for name,sha in {**plan['frozen_file_sha256'],**plan['orchestration_file_sha256']}.items():
        p=PurePosixPath(name);require(not p.is_absolute() and '..' not in p.parts,'Unsafe source path')
        require(digest(workspace/name)==sha,'Registered source bytes changed: '+name)
    decision=test_size(timing['wall_s'],remaining)
    require(decision['questions']>0,'Residual allowance cannot safely complete a registered held-out cohort')
    return {'started_at_utc':datetime.now(timezone.utc).isoformat(),'initial_workflow_verbatim':original,
        'controller_sha256':digest(controller),'decision':decision,'plan':plan,
        'new_heldout_outcomes_read':False,'source_sha256':digest(__file__)}


def main():
    runner.ROOT=ROOT
    plan=json.loads(Path(os.environ['VOC_FROZEN_RESUME_PLAN']).read_text())
    require(int(os.environ['VOC_DEADLINE_EPOCH'])==plan['provider_deadline_epoch']-600,'Incorrect guest deadline')
    seal=prepare(ROOT,plan,runner.remaining())
    with (ROOT/'FROZEN_RESUME.json').open('x') as handle:handle.write(json.dumps(seal,indent=2)+'\n')
    runner.write('TEST_SIZE_LOCK.json',seal['decision'])
    n=seal['decision']['questions'];controller=ROOT/'model/controller.json'
    runner.required('test',['/opt/voc-pilot/.venv-vllm0112/bin/python','-u','-m','scripts.measure_batch_voc','evaluation',
        '--config',f'configs/batch_voc_test{n}.json','--output',str(ROOT/'test'),'--refit-model',str(controller)],runner.remaining()-600)
    require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete' and
            digest(controller)==seal['controller_sha256'],'Incomplete test or changed controller')
    runner.write('completed.json',{'status':'complete','questions_per_configuration':n,
        'controller_sha256':seal['controller_sha256'],'test_answers_read_for_planning':False,
        'finished_at_utc':datetime.now(timezone.utc).isoformat(),'frozen_evaluation_resumed':True})
    print('FROZEN_EVALUATION_COMPLETE; archive then stop VM.',flush=True)


if __name__=='__main__':main()
