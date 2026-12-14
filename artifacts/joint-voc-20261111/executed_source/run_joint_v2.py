"""Run source-sealed six-action training and runtime-sized fresh confirmation."""
from __future__ import annotations
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import subprocess
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require

ROOT=Path('outputs/joint-voc-v2')


def test_size(timing8_wall,remaining):
    require(math.isfinite(timing8_wall) and timing8_wall>0 and math.isfinite(remaining) and remaining>=0,'Invalid timing inputs')
    estimates={n:1.25*timing8_wall*n/8+1200 for n in (128,96,64)}
    return {'questions':next((n for n in (128,96,64) if estimates[n]<=remaining),0),
        'estimates_seconds':estimates,'timing8_wall_seconds':timing8_wall,'remaining_seconds':remaining,
        'basis':'Training-side timing only; no held-out generation has started.'}


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    registry_path=Path('examples/cohorts/joint-voc-20261111/manifest.json');registry=json.loads(registry_path.read_text())
    for p,sha in registry['config_sha256'].items():require(digest(p)==sha,'Registered config changed')
    for name,sha in registry['cohort_sha256'].items():require(digest(registry_path.parent/name)==sha,'Registered bank changed')
    old='artifacts/joint-voc-20261111/previous-action-training-items.json'
    require(digest(old)==registry['old_action_training_snapshot_sha256'],'Old training labels changed')
    price=json.loads(Path('artifacts/joint-voc-20261111/ACTIVE_PRICE.json').read_text())
    execution=json.loads(Path('EXECUTION_PLAN.json').read_text())
    require(execution['project_total_limit_usd']==55 and execution['allowance_reset'] is False and
        execution['prior_conservative_project_planning_usd']>=41.660252621349656 and
        price['gpu_cpu_memory_usd_per_hour']<=execution['hourly_guard_usd'],'Invalid cumulative execution guard')
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    require(len(lines)==1 and lines[0].startswith('NVIDIA L4,'),'Require exactly one verified L4')
    runner.write('hardware.json',{'nvidia_smi':lines[0],'price_profile_sha256':digest('artifacts/joint-voc-20261111/ACTIVE_PRICE.json')})
    runner.write('study-plan.json',{**execution,'registry_sha256':digest(registry_path),
        'heldout_size_from_training_timing_only':True,'budget_resets':False})
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    runner.required('six-action-smoke',[python,'-u','-m','scripts.measure_joint_actions_v2',
        '--config','configs/joint_v2_timing8.json','--output',str(ROOT/'smoke'),'--smoke'],1800)
    runner.required('training',[python,'-u','-m','scripts.collect_joint_v2','--config','configs/joint_v2_train128.json',
        '--output',str(ROOT/'training')],min(22000,runner.remaining()-9000))
    runner.required('fit',[python,'-u','-m','scripts.train_joint_actions_v2','--package',str(ROOT/'training'),
        '--old-training',old,'--output',str(ROOT/'model'),'--gpu-rate',str(price['gpu_usd_per_hour'])],1800)
    controller=ROOT/'model/controller.json';controller.chmod(0o444);frozen=digest(controller)
    runner.write('MODEL_FREEZE.json',{'controller_sha256':frozen,'source_registry_sha256':digest(registry_path),
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'any_heldout_generation_started':False})
    runner.required('timing8',[python,'-u','-m','scripts.measure_joint_actions_v2',
        '--config','configs/joint_v2_timing8.json','--output',str(ROOT/'timing8'),'--model',str(controller)],min(3600,runner.remaining()-1800))
    timing=json.loads((ROOT/'timing8/manifest.json').read_text());require(timing['status']=='complete','Incomplete timing')
    lock=test_size(timing['wall_s'],runner.remaining());runner.write('TEST_SIZE_LOCK.json',lock)
    require(digest(controller)==frozen,'Frozen controller changed during timing');n=lock['questions']
    if n:
        runner.required('test',[python,'-u','-m','scripts.measure_joint_actions_v2',
            '--config',f'configs/joint_v2_test{n}.json','--output',str(ROOT/'test'),'--model',str(controller)],runner.remaining()-600)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete test')
    require(digest(controller)==frozen,'Frozen controller changed after test')
    runner.write('completed.json',{'status':'complete' if n else 'training_only_no_test_allowance',
        'questions_per_configuration':n,'controller_sha256':frozen,'test_answers_read_for_planning':False,
        'finished_at_utc':datetime.now(timezone.utc).isoformat()})
    print('JOINT_VOC_V2_FINISHED; archive then stop VM.',flush=True)


if __name__=='__main__':main()
