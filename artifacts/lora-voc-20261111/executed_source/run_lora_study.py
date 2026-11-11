"""Protected optional LoRA fitting and untouched confirmation on one allocated GPU."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest, require
from scripts.lora_study_design import REGISTRY, test_size

ROOT = Path('outputs/lora-voc-study')


def main():
    ROOT.mkdir(parents=True, exist_ok=False); runner.ROOT = ROOT
    registry = json.loads(REGISTRY.read_text())
    for path, sha in registry['config_sha256'].items(): require(digest(path) == sha, 'Registered config changed')
    for name, sha in registry['cohort_sha256'].items(): require(digest(REGISTRY.parent/name) == sha, 'Registered cohort changed')
    execution = json.loads(Path('EXECUTION_PLAN.json').read_text())
    require(execution['project_total_limit_usd'] == 55 and execution['allowance_reset'] is False and
        execution['prior_closed_planning_usd'] >= 41.910252621349656 and
        0 < execution['provider_deadline_epoch']-execution['provider_start_epoch'] <= 10800 and
        execution['guest_deadline_epoch'] <= execution['provider_deadline_epoch']-600 and
        execution['prior_planning_with_reserve_usd'] +
        (execution['provider_deadline_epoch']-execution['provider_start_epoch'])*execution['hourly_guard_usd']/3600 <= 54.75,
        'Invalid cumulative follow-up deadline or expense chain')
    price = json.loads(Path('artifacts/lora-voc-20261111/ACTIVE_PRICE.json').read_text())
    require(price['gpu_cpu_memory_usd_per_hour'] <= execution['hourly_guard_usd'], 'Actual price exceeds guard')
    v2 = Path('artifacts/joint-voc-20261111/run/model/controller.json')
    require(digest(v2) == registry['frozen_v2_controller_sha256'], 'Prior frozen controller changed')
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip()
    require(hardware.count('\n') == 0 and hardware.startswith('NVIDIA L4,'), 'Require exactly one L4')
    runner.write('hardware.json', {'nvidia_smi': hardware, 'price_sha256': digest('artifacts/lora-voc-20261111/ACTIVE_PRICE.json')})
    runner.write('study-plan.json', {**execution, 'registry_sha256': digest(REGISTRY), 'no_new_training_rollouts': True})
    python = '/opt/voc-pilot/.venv-vllm0112/bin/python'
    runner.required('cpu-controller-smoke', [python, '-m', 'scripts.lora_value_controller', '--self-test-cpu'], 90)
    # Fixed settings were registered before any confirmation answers. The
    # trainer also enforces its own shorter deadline on every minibatch.
    code = ("import time; from scripts.train_lora_action_values import train; "
        "train('artifacts/joint-voc-20261111/run/training', "
        "'artifacts/joint-voc-20261111/previous-action-training-items.json', 'outputs/lora-voc-study/model', "
        f"gpu_rate={price['gpu_usd_per_hour']!r}, deadline_epoch=min(time.time()+1700,{int(os.environ['VOC_DEADLINE_EPOCH'])}-1200))")
    runner.required('fit', [python, '-u', '-c', code], min(1800, runner.remaining()-5400))
    model = ROOT/'model'; controller = model/'controller.json'
    shutil.copyfile(model/'final/controller.json', controller)
    shutil.copyfile(model/'final/adapter_and_head.safetensors', model/'adapter_and_head.safetensors')
    controller.chmod(0o444); frozen = digest(controller); tensor_sha = digest(model/'adapter_and_head.safetensors')
    runner.write('MODEL_FREEZE.json', {'controller_sha256': frozen, 'adapter_and_head_sha256': tensor_sha,
        'source_registry_sha256': digest(REGISTRY), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'any_heldout_generation_started': False, 'acting_reasoner_modified': False})
    runner.required('timing8', [python, '-u', '-m', 'scripts.measure_lora_study', '--config', 'configs/lora_voc_timing8.json',
        '--output', str(ROOT/'timing8'), '--model', str(controller)], min(1800, runner.remaining()-1800))
    timing = json.loads((ROOT/'timing8/manifest.json').read_text()); require(timing['status'] == 'complete', 'Incomplete training timing')
    lock = test_size(timing['wall_s'], runner.remaining()); runner.write('TEST_SIZE_LOCK.json', lock)
    require(digest(controller) == frozen and digest(model/'adapter_and_head.safetensors') == tensor_sha, 'Frozen controller changed')
    n = lock['questions']
    if n:
        runner.required('test', [python, '-u', '-m', 'scripts.measure_lora_study', '--config', f'configs/lora_voc_test{n}.json',
            '--output', str(ROOT/'test'), '--model', str(controller)], runner.remaining()-300)
        require(json.loads((ROOT/'test/manifest.json').read_text())['status'] == 'complete', 'Incomplete confirmation')
    runner.write('completed.json', {'status': 'complete' if n else 'training_only_no_confirmation_allowance',
        'questions_per_configuration': n, 'controller_sha256': frozen, 'adapter_and_head_sha256': tensor_sha,
        'test_answers_read_for_planning': False, 'finished_at_utc': datetime.now(timezone.utc).isoformat()})
    print('LORA_VOC_FINISHED_ARCHIVE_AND_STOP', flush=True)


if __name__ == '__main__': main()
