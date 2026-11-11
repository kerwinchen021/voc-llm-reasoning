"""Prospective small LoRA confirmation design; no GPU allocation or test tuning."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from scripts.audit_compare_study import digest, require
from scripts.measure_joint_actions_v2 import MODEL

REGISTRY = Path('examples/cohorts/lora-voc-20261111/manifest.json')
PRIMARY = MODEL+'::LoRAVoC_budgeted_cost_1_latency_1_batch_8'
BASELINE = MODEL+'::Fixed_512_batch_8'


def configurations():
    cells = []
    def add(name, family, **options):
        name += '_batch_8'
        cells.append({'name': name, 'configuration_id': MODEL+'::'+name, 'family': family, 'batch_size': 8, **options})
    for budget in (0, 128, 256, 512, 768, 1024, 1536):
        add('Fixed_'+str(budget), 'fixed', budget=budget)
    add('JointVoC_v2_guarded_cost_1_latency_1', 'joint_v2', mode='guarded')
    add('LoRAVoC_accuracy_only', 'lora', mode='accuracy_only')
    for ratio in (.75, 1., 1.25):
        add(f'LoRAVoC_budgeted_cost_{ratio:g}_latency_{ratio:g}', 'lora', mode='budgeted',
            cost_ratio=ratio, latency_ratio=ratio)
    require(len(cells) == 12 and len({c['configuration_id'] for c in cells}) == 12, 'Changed fixed LoRA suite')
    return cells


def runtime_guard(prior_planning_usd, hourly_guard, maximum_seconds=10800):
    require(math.isfinite(prior_planning_usd) and 0 <= prior_planning_usd < 55 and
            math.isfinite(hourly_guard) and hourly_guard >= 1. and 0 < maximum_seconds <= 10800,
            'Invalid cumulative follow-up budget')
    # New storage/network reserve and shutdown cushion both carry into the cap.
    prior = prior_planning_usd + .10
    seconds = min(maximum_seconds, math.floor((55-prior-.25)/hourly_guard*3600))
    require(seconds >= 7200, 'Insufficient allowance for protected training AND confirmation')
    return {'prior_closed_planning_usd': prior_planning_usd, 'new_storage_network_reserve_usd': .10,
        'prior_planning_with_reserve_usd': prior, 'hourly_guard_usd': hourly_guard,
        'provider_seconds_limit': seconds, 'guest_seconds_limit': seconds-600, 'shutdown_margin_usd': .25,
        'worst_project_planning_usd': prior+seconds*hourly_guard/3600, 'project_total_limit_usd': 55,
        'allowance_reset': False}


def test_size(timing8_seconds, remaining_seconds):
    require(math.isfinite(timing8_seconds) and timing8_seconds > 0 and
            math.isfinite(remaining_seconds) and remaining_seconds >= 0, 'Invalid training-side timing')
    estimates = {n: 1.25*timing8_seconds*n/8+900 for n in (128, 96, 64)}
    return {'questions': next((n for n in (128, 96, 64) if estimates[n] <= remaining_seconds), 0),
        'estimates_seconds': estimates, 'timing8_seconds': timing8_seconds, 'remaining_seconds': remaining_seconds,
        'scope': 'Largest complete cohort fitting training-side time only; no test generation or accuracy used.'}


def prepare():
    import pyarrow.parquet as pq
    require(not REGISTRY.parent.exists(), 'Never replace the prospective question bank')
    old = Path('artifacts/joint-voc-20261111/previous-action-training-items.json')
    trained = Path('artifacts/joint-voc-20261111/run/model/controller.json')
    excluded = set(json.loads(trained.read_text())['training_questions']); sources = {}; historic_ids = set()
    for path in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(path)] = digest(path)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if 'question' in row: excluded.add(' '.join(row['question'].split()))
    for path in sorted(Path('artifacts').rglob('manifest.json')):
        data = json.loads(path.read_text()); ids = data.get('dataset', {}).get('ids', [])
        if ids:
            sources[str(path)] = digest(path); historic_ids.update(ids)
    official = Path('outputs/pinned-gsm8k/train.parquet')
    expected = json.loads(Path('examples/cohorts/joint-voc-20261111/manifest.json').read_text())['official_train_parquet_sha256']
    require(digest(official) == expected, 'Official data changed')
    rows = pq.read_table(official).to_pylist()
    for i, row in enumerate(rows):
        if f'gsm8k:train:{i}' in historic_ids: excluded.add(' '.join(row['question'].split()))
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(('lora-voc-20261111:'+rows[i]['question']).encode()).hexdigest())
    selected = []
    for i in order:
        key = ' '.join(rows[i]['question'].split())
        if key in excluded: continue
        excluded.add(key)
        selected.append({'id': f'gsm8k:train:{i}', 'question': rows[i]['question'],
            'answer': rows[i]['answer'].rsplit('####', 1)[1].strip(), 'grader': 'numeric_v2'})
        if len(selected) == 128: break
    require(len(selected) == 128, 'Insufficient untouched questions')
    REGISTRY.parent.mkdir(parents=True)
    timing = [json.loads(line) for line in Path('examples/cohorts/joint-voc-20261111/timing8.jsonl').read_text().splitlines()]
    banks = {'timing8': timing, **{f'test{n}': selected[:n] for n in (64, 96, 128)}}
    files = {}; configs = {}
    for name, questions in banks.items():
        file = REGISTRY.parent/(name+'.jsonl'); file.write_text(''.join(json.dumps(q)+'\n' for q in questions)); files[file.name] = digest(file)
        data = json.loads(Path('configs/joint_v2_timing8_data.json').read_text())
        data['model']['local_files_only'] = True
        data.update(name='lora-voc-'+name, purpose='evaluation' if name.startswith('test') else 'development')
        data['data'].update(path='../'+file.as_posix(), limit=None)
        config = Path('configs')/('lora_voc_'+name+'_data.json'); config.write_text(json.dumps(data, indent=2)+'\n'); configs[str(config)] = digest(config)
        spec = json.loads(Path('configs/joint_v2_timing8.json').read_text()); spec.update(run_config=config.name, repeats=1)
        config = Path('configs')/('lora_voc_'+name+'.json'); config.write_text(json.dumps(spec, indent=2)+'\n'); configs[str(config)] = digest(config)
    registry = {'scope': 'Optional fixed-design LoRA confirmation; a new question-held-out GSM8K train-split bank, not official test.',
        'training_questions': 512, 'new_training_generation': False, 'untouched_test_bank_questions': 128,
        'source_official_split': 'train', 'official_train_parquet_sha256': expected, 'cohort_sha256': files,
        'config_sha256': configs, 'exclusion_sources_sha256': sources, 'historical_ids_checked': len(historic_ids),
        'frozen_v2_controller_sha256': digest(trained), 'cached_training_sha256': digest(old),
        'configurations': configurations(), 'primary_configuration': PRIMARY, 'primary_baseline': BASELINE,
        'size_rule': 'Largest128/96/64 fitting1.25*training_timing8*N/8+900<=remaining guest time.',
        'new_gpu_allocation_started': False, 'prior_v2_test_outcomes_opened_at_registration': False,
        'lora_hyperparameters_fixed_before_confirmation': {'epochs': 4, 'rank': 8, 'alpha': 16, 'seed': 42,
            'adapter_lr': .0001, 'head_lr': .0005, 'outer_folds': 4}, 'source_sha256': digest(__file__)}
    REGISTRY.write_text(json.dumps(registry, indent=2)+'\n')
    return registry


if __name__ == '__main__':
    report = prepare(); print(json.dumps({'registered': len(report['configurations']), 'untouched_bank': 128, 'gpu_started': False}))
