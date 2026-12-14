"""Protected acquisition, calibration selection and frozen test in one GPU session."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('outputs/gain-study-001')


def write(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2)+'\n')


def remaining():
    return int(os.environ['VOC_DEADLINE_EPOCH'])-time.time()-300


def phase(name, command, seconds):
    seconds = min(int(seconds), int(remaining()))
    if seconds < 30:
        raise RuntimeError('Insufficient protected time for next phase')
    state = {'phase': name, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
             'timeout_seconds': seconds, 'remaining_seconds': remaining()}
    write('current_phase.json', state)
    print(json.dumps(state), flush=True)
    start = time.perf_counter()
    with (ROOT/(name+'.log')).open('x') as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    state.update(exit_code=code, wall_s=time.perf_counter()-start)
    write(name+'-phase.json', state)
    print(json.dumps({'phase_done': name, 'exit_code': code, 'wall_s': state['wall_s']}), flush=True)
    return code


def required(*args):
    if phase(*args) != 0:
        raise RuntimeError('Phase failed; preserve output and do not score incomplete data')


def choose_test_size(maximum, prefix_rate, seconds_left):
    safe_rate = max(1., min(80., .6*prefix_rate))
    per_question = 6500/safe_rate+3
    options = [n for n in (200, 100, 50, 30, 20) if n <= maximum and n*per_question+1200 <= seconds_left]
    if not options:
        raise RuntimeError('Insufficient protected time for 20 complete fresh test questions')
    return max(options), safe_rate


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    write('budget_guard.json', {'project_total_limit_usd': 20, 'prior_rounds_reserved_usd': 10,
          'current_round_planning_usd': 10, 'current_gpu_seconds_ceiling': 28800,
          'used_gpu_seconds_before_this_session': int(os.environ.get('VOC_PRIOR_GPU_SECONDS', '0')),
          'runtime_envelope_usd_per_hour': 1, 'current_network_storage_reserve_usd': 2,
          'note': 'Conservative runtime envelope, not a live invoice cap; billing lags.'})
    hf_python = '/opt/voc-pilot/.venv/bin/python'
    fast_python = '/opt/voc-pilot/.venv-vllm0112/bin/python'
    code = phase('fast-compatibility', ['bash', 'scripts/setup_fast_env.sh'], min(1200, remaining()-3*3600))
    fast = code == 0 and (ROOT/'fast_probe.json').exists()
    if fast:
        probe = json.loads((ROOT/'fast_probe.json').read_text())
        fast = probe['compatibility_passed'] and max(probe['batch_sizes']) > 1
    backend, python = ('vllm', fast_python) if fast else ('hf', hf_python)
    # Compiler tools such as ninja must be visible to spawned engine workers,
    # not only importable from the absolute interpreter path.
    os.environ['PATH'] = str(Path(python).parent)+os.pathsep+os.environ['PATH']
    write('backend_choice.json', {'backend': backend, 'basis': 'Compatibility and timing only; no benchmark scores',
                                 'profile_exit_code': code})
    required('offline-tests', [python, '-m', 'unittest', 'discover', '-s', 'tests', '-q'], 120)
    if fast:
        collection = ROOT/'collection100-r4'
        required('collect100-r4', [python, '-u', '-m', 'voc_controller', 'collect-batched',
                 '--config', 'configs/controller_gain100_vllm_train_r4.json', '--output', str(collection)],
                 remaining()-3*3600)
        sources = [str(collection)]
    else:
        collection = ROOT/'collection50-r2'
        required('collect50-r2', [python, '-u', '-m', 'voc_controller', 'collect',
                 '--config', 'configs/controller_gain50_hf_train_r2.json', '--output', str(collection)],
                 min(180*60, remaining()-175*60))
        if remaining() >= 300*60:
            extended = ROOT/'collection50-r4'
            required('extend50-r4', [python, '-u', '-m', 'voc_controller', 'extend',
                     '--config', 'configs/controller_gain50_hf_train_r4.json', '--parent', str(collection),
                     '--output', str(extended)], min(140*60, remaining()-175*60))
            collection = extended
        sources = ['artifacts/repeat4-investment-20261109/collection', str(collection)]
    models = ROOT/'models'
    required('fit-suite', [python, '-m', 'voc_controller', 'train-gain-suite', '--inputs', *sources,
                          '--output', str(models)], 300)
    original = Path('artifacts/tradeoff-dev20-20261108/model-penalty-0.1.json').read_bytes()
    legacy = json.loads(original)
    legacy.update(policy_name='LegacyFrozen20_lambda_0.1', original_artifact_sha256=hashlib.sha256(original).hexdigest())
    (models/'legacy-frozen20.json').write_text(json.dumps(legacy, indent=2)+'\n')
    registry = json.loads((models/'registry.json').read_text())
    registry['model_paths'].append('legacy-frozen20.json')
    registry['models']['legacy-frozen20.json'] = hashlib.sha256((models/'legacy-frozen20.json').read_bytes()).hexdigest()
    (models/'registry.json').write_text(json.dumps(registry, indent=2)+'\n')
    states = [json.loads(line)['state'] for line in (collection/'states.jsonl').read_text().splitlines()]
    prefix_rate = sum(len(s['reasoning']) for s in states)/sum(s['prefix_wall_s'] for s in states)
    maximum = 200 if fast else 50
    count, safe_rate = choose_test_size(maximum, prefix_rate, remaining())
    bank = 'gain-bank-20261109' if fast else 'gain-study-20261109'
    size = 200 if fast else 50
    data = json.loads(Path(f'configs/controller_gain{size}_{backend}_test_data.json').read_text())
    data['data'].update(limit=count, path=str(Path(f'examples/cohorts/{bank}/test{size}.jsonl').resolve()))
    write('test-data.json', data)
    spec = json.loads(Path(f'configs/controller_gain{size}_{backend}_test_r2.json').read_text())
    spec['run_config'] = 'test-data.json'
    write('test-config.json', spec)
    write('frozen_policy_registry.json', {'models': registry['models'], 'test_questions': count,
          'test_config_sha256': hashlib.sha256((ROOT/'test-config.json').read_bytes()).hexdigest(),
          'test_data_config_sha256': hashlib.sha256((ROOT/'test-data.json').read_bytes()).hexdigest(),
          'solo_prefix_tokens_per_second': prefix_rate, 'planning_tokens_per_second': safe_rate,
          'planning_tokens_per_test_question': 6500, 'remaining_seconds_at_freeze': remaining(),
          'test_outcomes_used_for_selection': False, 'primary_penalty': .1,
          'quality_targets': [.6, .7, .8],
          'curve_note': 'Inference cost versus accuracy, same-budget advantage and same-quality cost saving. Training cost separate.'})
    print(f'MODELS_AND_TEST_SIZE_FROZEN questions={count}', flush=True)
    required('heldout-test', [python, '-u', '-m', 'voc_controller', 'compare',
             '--config', str(ROOT/'test-config.json'), '--models',
             *[str(models/name) for name in registry['model_paths']],
             '--self-assess', '--output', str(ROOT/'comparison')], remaining()-300)
    write('completed.json', {'status': 'complete', 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
          'backend': backend, 'training_sources': sources, 'test_questions': count})
    print('GAIN_STUDY_COMPLETE; original outputs saved; stop VM after copying.', flush=True)


if __name__ == '__main__':
    main()
