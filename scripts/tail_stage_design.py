"""Prospective USD5 training/calibration pilot, cumulative ceilingUSD60."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from scripts.audit_compare_study import digest, require
from scripts.joint_actions_v2 import ACTION_IDS

ART = Path('artifacts/batch-tail-stage-a-20261111')
REGISTRY = Path('examples/cohorts/batch-tail-stage-a-20261111/manifest.json')
MODEL = 'Qwen/Qwen3-0.6B'
OLD_MODEL = Path('artifacts/lora-voc-20261111/run/model')


def guard(prior, hourly, failure_reserve=0.):
    require(math.isfinite(prior) and 53.4047248435 <= prior < 60 and
        math.isfinite(hourly) and 1 <= hourly <= 1.1 and
        math.isfinite(failure_reserve) and 0 <= failure_reserve < .2, 'Invalid cumulative pilot account')
    reserve = .6
    # Two minutes inside the four-hour billing envelope protect STOPPING time.
    seconds = min(14280, math.floor((min(5., 60-prior)-reserve-failure_reserve)/hourly*3600)-120)
    require(seconds >= 10800, 'Insufficient allowance for a complete protected pilot')
    return {'project_total_limit_usd': 60, 'new_stage_allowance_usd': 5.,
        'prior_closed_planning_usd': prior, 'storage_network_shutdown_reserve_usd': reserve,
        'failed_request_planning_reserve_usd': failure_reserve, 'hourly_guard_usd': hourly,
        'provider_seconds_limit': seconds, 'guest_seconds_limit': seconds-600,
        'shutdown_compute_cushion_seconds': 120,
        'worst_cumulative_planning_usd': prior+reserve+failure_reserve+(seconds+120)*hourly/3600,
        'allowance_reset': False, 'stage_b_authorized': False}


def train_size(first_block_seconds, remaining):
    require(math.isfinite(first_block_seconds) and first_block_seconds > 0 and
        math.isfinite(remaining) and remaining >= 0, 'Invalid runtime-only collection sizing')
    estimates = {n: 1.2*first_block_seconds*(n/8-1)+4200 for n in (128, 96, 64)}
    return {'questions': next((n for n in estimates if estimates[n] <= remaining), 0),
        'estimates_remaining_seconds': estimates, 'first_training_block_seconds': first_block_seconds,
        'remaining_seconds': remaining, 'accuracy_input_used': False}


def configurations():
    cells = []
    def add(name, family, **options):
        name += '_batch_8'; cells.append({'name': name, 'configuration_id': MODEL+'::'+name,
            'family': family, 'batch_size': 8, **options})
    for budget in (0, 128, 512, 1536): add('Fixed_'+str(budget), 'fixed', budget=budget)
    add('FixedVerify512', 'fixed', action_id='VERIFY512', budget=512)
    add('PublishedLoRA_budgeted_1', 'lora_old', mode='budgeted')
    for ratio in (.9, 1., 1.1):
        add(f'TailVoC_point_cost_{ratio:g}', 'tail', quality_risk=0., cost_ratio=ratio, latency_ratio=1.)
    add('TailVoC_risk_cost_1', 'tail', quality_risk=.1, cost_ratio=1., latency_ratio=1.)
    require(len(cells) == 10, 'Pilot configuration count changed')
    return cells


def prepare():
    import pyarrow.parquet as pq
    require(not REGISTRY.parent.exists() and not (ART/'old512-training-items.json').exists(), 'Never replace a registered bank')
    ART.mkdir(exist_ok=True)
    old = json.loads(Path('artifacts/joint-voc-20261111/previous-action-training-items.json').read_text())['items']
    old += json.loads(Path('artifacts/joint-voc-20261111/run/training/new-training-items.json').read_text())
    require(len(old) == 512 and len({r['question_key'] for r in old}) == 512, 'Changed previous training set')
    excluded = {r['question_key'] for r in old}; sources = {}; historic = set()
    for p in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(p)] = digest(p)
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if 'question' in r: excluded.add(' '.join(r['question'].split()))
    for p in sorted(Path('artifacts').rglob('manifest.json')):
        ids = json.loads(p.read_text()).get('dataset', {}).get('ids', [])
        if ids: sources[str(p)] = digest(p); historic.update(ids)
    official = Path('outputs/pinned-gsm8k/train.parquet')
    require(digest(official) == json.loads(Path('examples/cohorts/joint-voc-20261111/manifest.json').read_text())['official_train_parquet_sha256'], 'Official source changed')
    rows = pq.read_table(official).to_pylist()
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(('tail-stage-a-20261111:'+rows[i]['question']).encode()).hexdigest())
    selected = []
    for i in order:
        r = rows[i]; key = ' '.join(r['question'].split())
        if key in excluded or f'gsm8k:train:{i}' in historic: continue
        excluded.add(key); selected.append({'id': f'gsm8k:train:{i}', 'question': r['question'],
            'answer': r['answer'].rsplit('####', 1)[1].strip(), 'grader': 'numeric_v2'})
        if len(selected) == 160: break
    require(len(selected) == 160, 'Insufficient new questions')
    REGISTRY.parent.mkdir(parents=True); files = {}; configs = {}
    for name, bank in (('train128', selected[:128]), ('timing8', selected[:8]), ('smoke32', selected[128:])):
        p = REGISTRY.parent/(name+'.jsonl'); p.write_text(''.join(json.dumps(r)+'\n' for r in bank)); files[p.name] = digest(p)
        data = json.loads(Path('configs/lora_voc_timing8_data.json').read_text())
        data.update(name='tail-stage-a-'+name, purpose='development'); data['data']['path'] = '../'+str(p)
        cfg = Path('configs')/('tail_stage_a_'+name+'_data.json'); cfg.write_text(json.dumps(data, indent=2)+'\n'); configs[str(cfg)] = digest(cfg)
        spec = json.loads(Path('configs/joint_v2_train128.json').read_text()); spec.update(run_config=cfg.name, repeats=2)
        cfg = Path('configs')/('tail_stage_a_'+name+'.json'); cfg.write_text(json.dumps(spec, indent=2)+'\n'); configs[str(cfg)] = digest(cfg)
    p = ART/'old512-training-items.json'; p.write_text(json.dumps({'items': old, 'scope': 'Previously fitting questions only; no evaluation labels.'})+'\n')
    reg = {'scope': 'Prospective training/calibration pilot; fresh32 smoke is development evidence, not a final paper test.',
        'cohort_sha256': files, 'config_sha256': configs, 'exclusion_sources_sha256': sources,
        'official_train_parquet_sha256': digest(official), 'old_fit_only_questions': 512,
        'old_training_sha256': digest(p), 'old_value_model_sha256': digest(OLD_MODEL/'controller.json'),
        'old_adapter_sha256': digest(OLD_MODEL/'adapter_and_head.safetensors'),
        'uniform_repeats': 2, 'mixed_contexts_per_block': 8, 'total_contexts_per_block': 20,
        'training_size_rule': 'Largest128/96/64 fitting1.2*first_block_seconds*(N/8-1)+4200<=remaining; no quality input.',
        'configs': configurations(), 'primary': MODEL+'::TailVoC_point_cost_1_batch_8',
        'baseline': MODEL+'::Fixed_512_batch_8', 'new_gpu_started': False,
        'fixed_training': {'epochs': 4, 'rank': 8, 'alpha': 16, 'outer_folds': 4,
            'loss': 'BCE +0.1 cost Huber +0.5 paired reference gain MSE +0.1 gain-sign ranking'},
        'feature_forward': 'Batched exact-prefix BF16 learned encoders for both old and new policies; no truncation.',
        'source_sha256': digest(__file__)}
    REGISTRY.write_text(json.dumps(reg, indent=2)+'\n'); return reg


if __name__ == '__main__':
    r = prepare(); print(json.dumps({'new_training_bank': 128, 'fresh_smoke_bank': 32,
        'configurations': len(r['configs']), 'gpu_started': False}))
