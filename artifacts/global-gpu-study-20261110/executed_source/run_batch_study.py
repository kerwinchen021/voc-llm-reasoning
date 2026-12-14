"""Run registered batch study; lock size from training-side runtime before test."""
from __future__ import annotations

from datetime import datetime,timezone
import json
import math
import os
import re
from pathlib import Path
import subprocess

from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require

ROOT=Path('outputs/batch-study-001')


def test_size(timing16_wall,remaining):
    require(math.isfinite(timing16_wall) and timing16_wall>0 and math.isfinite(remaining) and remaining>=0,'Invalid runtime inputs')
    estimates={n:1.25*timing16_wall*n/16+1200 for n in (128,96,64)}
    selected=next((n for n in (128,96,64) if estimates[n]<=remaining),0)
    return {'questions':selected,'estimates_seconds':estimates,'timing16_wall_seconds':timing16_wall,
        'remaining_seconds':remaining,'basis':'Training-side timing only; no held-out generation has started.'}


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    registry=json.loads(Path('examples/cohorts/batch-voc-20261110/manifest.json').read_text())
    for p,sha in registry['config_sha256'].items():require(digest(p)==sha,'Registered config changed')
    for name,sha in registry['cohort_sha256'].items():
        require(digest(Path('examples/cohorts/batch-voc-20261110')/name)==sha,'Registered bank changed')
    old='artifacts/batch-voc-20261110/old-training-items.json'
    require(digest(old)==registry['old_training_snapshot_sha256'],'Old fitting-only labels changed')
    mode=os.environ.get('VOC_BATCH_PROVISIONING_MODEL','STANDARD')
    price_path=os.environ.get('VOC_BATCH_VERIFIED_PRICE','STANDARD_PRICE_BEFORE_VERIFIED.json' if mode=='STANDARD' else 'PRICE_BEFORE_VERIFIED.json')
    price=json.loads((Path('artifacts/batch-voc-20261110')/price_path).read_text())
    require(price['status']=='passed' and price['gpu_model']==os.environ.get('VOC_BATCH_GPU_LABEL','NVIDIA T4') and price['provisioning_model']==mode and
            price['gpu_cpu_memory_usd_per_hour']<=float(os.environ.get('VOC_GPU_HOURLY_GUARD','1')),
            'Require verified regional rate within the cost-weighted runtime guard')
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    require(len(lines)==1,'Require exactly one visible GPU')
    label,memory,driver=[s.strip() for s in lines[0].split(',')]
    require(re.search(r'\b'+re.escape(price['gpu_model'].split()[-1])+r'\b',label),'Actual GPU differs from verified price profile')
    runner.write('hardware.json',{'gpu_name':label,'memory_mib':float(memory),'driver_version':driver,
        'price_profile_sha256':digest(Path('artifacts/batch-voc-20261110')/price_path)})
    runner.write('study-plan.json',{'project_total_limit_usd':45,'prior_rounded_seconds':int(os.environ['VOC_PRIOR_GPU_SECONDS']),
        'registry_sha256':digest('examples/cohorts/batch-voc-20261110/manifest.json'),
        'heldout_size_from_training_timing_only':True,'budget_resets':False,'provisioning_model':mode,
        'conservative_hourly_guard_usd':float(os.environ.get('VOC_GPU_HOURLY_GUARD','1')),
        'prior_conservative_project_planning_usd':float(os.environ.get('VOC_PRIOR_PLANNING_USD',13+int(os.environ['VOC_PRIOR_GPU_SECONDS'])/3600))})
    for mode in ('wave_legacy','continuous'):
        runner.required('smoke-'+mode,[python,'-u','-m','scripts.measure_batch_voc','smoke',
            '--config','configs/cost_latency_0p6b_pilot8.json','--output',str(ROOT/('smoke-'+mode)),
            '--service-mode',mode],1800)
    runner.required('training',[python,'-u','-m','scripts.measure_batch_voc','training',
        '--config','configs/batch_voc_train64.json','--output',str(ROOT/'training')],8400)
    runner.required('fit',[python,'-u','-m','scripts.batch_value','--package',str(ROOT/'training'),
        '--old-training',old,'--output',str(ROOT/'model'),'--gpu-rate',str(price['gpu_usd_per_hour'])],1800)
    controller=ROOT/'model/controller.json';controller.chmod(0o444)
    frozen=digest(controller)
    runner.write('MODEL_FREEZE.json',{'controller_sha256':frozen,'source_registry_sha256':digest('examples/cohorts/batch-voc-20261110/manifest.json'),
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'any_heldout_generation_started':False})
    runner.required('timing16',[python,'-u','-m','scripts.measure_batch_voc','evaluation',
        '--config','configs/batch_voc_timing16.json','--output',str(ROOT/'timing16'),'--refit-model',str(controller)],
        min(7200,runner.remaining()-1800))
    timing=json.loads((ROOT/'timing16/manifest.json').read_text());require(timing['status']=='complete','Incomplete time measurement')
    decision=test_size(timing['wall_s'],runner.remaining());runner.write('TEST_SIZE_LOCK.json',decision)
    require(digest(controller)==frozen,'Frozen controller changed during timing')
    n=decision['questions']
    if n:
        runner.required('test',[python,'-u','-m','scripts.measure_batch_voc','evaluation',
            '--config',f'configs/batch_voc_test{n}.json','--output',str(ROOT/'test'),'--refit-model',str(controller)],
            runner.remaining()-600)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status']=='complete','Incomplete test')
    require(digest(controller)==frozen,'Frozen controller changed after test')
    runner.write('completed.json',{'status':'complete' if n else 'training_only_no_test_allowance',
        'questions_per_configuration':n,'controller_sha256':frozen,
        'test_answers_read_for_planning':False,'finished_at_utc':datetime.now(timezone.utc).isoformat()})
    print('BATCH_STUDY_FINISHED; archive then stop VM.',flush=True)


if __name__=='__main__':main()
