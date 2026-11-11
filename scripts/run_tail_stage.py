"""One protected training/calibration pilot; never authorize the USD15 extension."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest, require
from scripts.tail_stage_design import ART, REGISTRY

ROOT = Path('outputs/tail-stage-a')


def main():
    ROOT.mkdir(parents=True, exist_ok=False); runner.ROOT = ROOT
    execution = json.loads(Path('EXECUTION_PLAN.json').read_text()); reg = json.loads(REGISTRY.read_text())
    require(execution['project_total_limit_usd'] == 60 and execution['new_stage_allowance_usd'] == 5
        and execution['stage_b_authorized'] is False and execution['allowance_reset'] is False
        and execution['provider_deadline_epoch']-execution['provider_start_epoch'] <= 14280
        and execution['guest_deadline_epoch'] <= execution['provider_deadline_epoch']-600
        and execution['worst_cumulative_planning_usd'] < 60, 'Invalid stageA protection')
    for name, sha in reg['cohort_sha256'].items(): require(digest(REGISTRY.parent/name) == sha, 'Question bank changed')
    for path, sha in reg['config_sha256'].items(): require(digest(path) == sha, 'Registered config changed')
    price = json.loads((ART/'ACTIVE_PRICE.json').read_text())
    require(price['gpu_cpu_memory_usd_per_hour'] <= execution['hourly_guard_usd'], 'Price exceeds guard')
    smi = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip()
    require(smi.startswith('NVIDIA L4,') and '\n' not in smi, 'Require exactly one L4')
    runner.write('hardware.json', {'nvidia_smi': smi, 'price_sha256': digest(ART/'ACTIVE_PRICE.json')})
    runner.write('study-plan.json', {**execution, 'registry_sha256': digest(REGISTRY), 'smoke_outcomes_used_for_training': False})
    python = '/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['VOC_COLLECTION_DEADLINE'] = str(int(os.environ['VOC_DEADLINE_EPOCH'])-3900)
    runner.required('collection', [python, '-u', '-m', 'scripts.collect_tail_stage',
        '--config', 'configs/tail_stage_a_train128.json', '--output', str(ROOT/'training')], runner.remaining()-3900)
    deadline = min(time.time()+1500, int(os.environ['VOC_DEADLINE_EPOCH'])-1700)
    runner.required('fit', [python, '-u', '-m', 'scripts.train_tail_stage', '--package', str(ROOT/'training'),
        '--output', str(ROOT/'model'), '--gpu-rate', str(price['gpu_usd_per_hour']), '--deadline', str(deadline)],
        min(1600, runner.remaining()-1700))
    model = ROOT/'model'; freeze = {p: digest(model/p) for p in
        ('controller.json', 'adapter_and_head.safetensors', 'resource-model.json')}
    runner.write('MODEL_FREEZE.json', {'sha256': freeze, 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'any_fresh_smoke_generation_started': False})
    for name in freeze: (model/name).chmod(0o444)
    runner.required('timing8', [python, '-u', '-m', 'scripts.measure_tail_stage', '--config', 'configs/tail_stage_a_timing8.json',
        '--output', str(ROOT/'timing8'), '--model', str(model), '--blocks', '1', '--role', 'timing'],
        min(900, runner.remaining()-900))
    timing = json.loads((ROOT/'timing8/manifest.json').read_text())
    require(timing['status'] == 'complete', 'Incomplete training-side timing')
    estimated = 1.25*timing['wall_s']*4+300
    run_smoke = estimated <= runner.remaining()-300
    runner.write('SMOKE_SIZE_LOCK.json', {'fresh_questions': 32 if run_smoke else 0,
        'estimated_seconds': estimated, 'remaining_seconds': runner.remaining(),
        'basis': 'Training-bank timing only; no smoke answers used.'})
    if run_smoke:
        runner.required('smoke32', [python, '-u', '-m', 'scripts.measure_tail_stage', '--config', 'configs/tail_stage_a_smoke32.json',
            '--output', str(ROOT/'smoke32'), '--model', str(model)], runner.remaining()-300)
        require(json.loads((ROOT/'smoke32/manifest.json').read_text())['status'] == 'complete', 'Incomplete smoke cohort')
    require(all(digest(model/p) == sha for p, sha in freeze.items()), 'Frozen model changed')
    runner.write('completed.json', {'status': 'complete' if run_smoke else 'training_and_calibration_only',
        'fresh_smoke_questions': 32 if run_smoke else 0, 'frozen_model_sha256': freeze,
        'smoke_accuracy_used_for_runtime_planning': False, 'stage_b_started': False,
        'finished_at_utc': datetime.now(timezone.utc).isoformat()})
    print('TAIL_STAGE_A_FINISHED_ARCHIVE_AND_STOP', flush=True)


if __name__ == '__main__': main()
