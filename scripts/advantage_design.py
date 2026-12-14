"""Prospective frozen-encoder advantage study under the user's cumulative USD70 cap."""
from pathlib import Path
import hashlib, json, math
from scripts.audit_compare_study import digest, require

ART = Path('artifacts/advantage-voc-20261112')
BASE_REGISTRY = Path('examples/cohorts/advantage-voc-20261112/manifest.json')
REGISTRY = Path('examples/cohorts/advantage-voc-20261112/manifest-v3.json')
PREVIOUS = Path('artifacts/restart-risk-20261111')
ENCODER = PREVIOUS/'run/model'
MODEL = 'Qwen/Qwen3-0.6B'
PRICES = (0., .025, .05, .075, .1, .15, .2, .3, .4)
TRAIN_ACTIONS = ('STOP', 'CONTINUE128', 'CONTINUE512', 'CONTINUE1536', 'RESTART512')


def configurations():
    rows = []
    def add(name, family, **kw):
        name += '_batch_8'
        rows.append(dict(name=name, configuration_id=MODEL+'::'+name, family=family, batch_size=8, **kw))
    for budget in (0, 128, 512, 1024, 1536): add('Fixed_'+str(budget), 'fixed', budget=budget)
    add('FixedVerify512', 'fixed', budget=512, action_id='VERIFY512')
    for t in (.7, .8, .9): add('ConfidenceStop'+str(round(t*100)), 'confidence', threshold=t)
    for t in (.7, .8, .9): add('MatchedConfidenceStop'+str(round(t*100)), 'matched_confidence', threshold=t)
    add('PreviousRisk02', 'risk_previous', price=.2, tail_weight=.35)
    for p in PRICES: add('AdvantageVoC_price_'+f'{p:g}', 'advantage' if p else 'advantage_accuracy', price=p)
    require(len(rows) == 22, 'Changed amended prospective grid')
    return rows


def guard(prior, hourly, failed=0.):
    closed = json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
    require(abs(prior-closed) < 1e-9 and math.isfinite(hourly) and 1 <= hourly <= 1.1
        and math.isfinite(failed) and 0 <= failed < .5, 'Invalid carried account/rate')
    reserve = .8
    seconds = min(25200, math.floor((70-prior-reserve-failed)/hourly*3600)-120)
    require(seconds >= 18000, 'Insufficient remaining cap for this registered design')
    return dict(prior_closed_planning_usd=prior, project_total_limit_usd=70.,
        new_stage_allowance_usd=70-prior, storage_network_shutdown_reserve_usd=reserve,
        failed_request_planning_reserve_usd=failed, hourly_guard_usd=hourly,
        provider_seconds_limit=seconds, guest_seconds_limit=seconds-600,
        shutdown_compute_cushion_seconds=120, allowance_reset=False,
        worst_cumulative_planning_usd=prior+reserve+failed+(seconds+120)*hourly/3600,
        further_stage_authorized=False)


def evaluation_size(timing_seconds, seconds_left):
    require(timing_seconds > 0 and seconds_left > 0, 'Invalid time-only sizing evidence')
    for n in (192, 128, 64):
        if 1.2*timing_seconds*n/8+300 <= seconds_left-300: return n
    return 0


def prepare():
    import pyarrow.parquet as pq
    require(not REGISTRY.exists(), 'Never overwrite prospective registration')
    train = Path('outputs/pinned-gsm8k/train.parquet'); test = Path('outputs/pinned-gsm8k/test.parquet')
    excluded = set(); ids = set(); sources = {}
    for p in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(p)] = digest(p)
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if 'question' in r: excluded.add(' '.join(r['question'].split()))
            if 'id' in r: ids.add(r['id'])
    for p in sorted(Path('artifacts').rglob('manifest.json')):
        d = json.loads(p.read_text()); old = d.get('dataset', {}).get('ids', [])
        if old: sources[str(p)] = digest(p); ids.update(old)
    for p in sorted(Path('artifacts').rglob('states.jsonl')):
        sources[str(p)] = digest(p)
        for line in p.read_text().splitlines():
            r = json.loads(line); state = r.get('state', r)
            if 'question' in state: excluded.add(' '.join(state['question'].split()))
            if 'problem_id' in state: ids.add(state['problem_id'])
    from scripts.train_restart_risk import cached
    old = cached(); require(len(old) == 640, 'Changed encoder-fitting lineage')
    excluded.update(r['question_key'] for r in old)
    def bank(path, split, count):
        records = pq.read_table(path).to_pylist(); result = []
        order = sorted(range(len(records)), key=lambda i: hashlib.sha256(
            ('advantage-voc-20261112:'+split+':'+records[i]['question']).encode()).hexdigest())
        for i in order:
            r = records[i]; key = ' '.join(r['question'].split()); pid = f'gsm8k:{split}:{i}'
            if key in excluded or pid in ids: continue
            result.append(dict(id=pid, question=r['question'], answer=r['answer'].rsplit('####', 1)[1].strip(), grader='numeric_v2'))
            excluded.add(key); ids.add(pid)
            if len(result) == count: break
        require(len(result) == count, 'Insufficient unused official bank')
        return result
    fitting = bank(train, 'train', 256); fresh = bank(test, 'test', 192)
    REGISTRY.parent.mkdir(parents=True); ART.mkdir(parents=True, exist_ok=True)
    banks = {}; configs = {}
    for name, rows in [('train256', fitting), ('timing8', fitting[:8])]+[(f'test{n}', fresh[:n]) for n in (64, 128, 192)]:
        path = REGISTRY.parent/(name+'.jsonl'); path.write_text(''.join(json.dumps(r)+'\n' for r in rows)); banks[path.name] = digest(path)
        data = json.loads(Path('configs/tail_stage_a_train128_data.json').read_text())
        data.update(name='advantage-voc-'+name, purpose='evaluation' if name.startswith('test') else 'development')
        data['data'].update(split='test' if name.startswith('test') else 'train', path='../'+str(path))
        dst = Path('configs')/('advantage_'+name+'_data.json'); dst.write_text(json.dumps(data, indent=2)+'\n'); configs[str(dst)] = digest(dst)
        spec = json.loads(Path('configs/tail_stage_a_train128.json').read_text()); spec['run_config'] = dst.name
        dst = Path('configs')/('advantage_'+name+'.json'); dst.write_text(json.dumps(spec, indent=2)+'\n'); configs[str(dst)] = digest(dst)
    inputs = [ENCODER/'controller.json', ENCODER/'adapter_and_head.safetensors', ENCODER/'resource-model.json',
        Path('artifacts/batch-tail-stage-a-20261111/old512-training-items.json'),
        Path('artifacts/batch-tail-stage-a-20261111/run/training/new-training-items.json')]
    reg = dict(source_sha256=digest(__file__), cohort_sha256=banks, config_sha256=configs,
        source_parquet_sha256={'train': digest(train), 'test': digest(test)}, exclusion_sources_sha256=sources,
        fitting_input_sha256={str(p): digest(p) for p in inputs}, configurations=configurations(),
        new_fitting_questions=256, new_fitting_rollouts_per_action=2, train_actions=list(TRAIN_ACTIONS),
        physical_contexts_per_block=12, fitting_source='official GSM8K train', test_source='unused official GSM8K test',
        training_size_rule='Largest of256/192/128 with1.15*first12-context-block seconds*n/8+9000 <= remaining after first block; no accuracy use.',
        test_size_rule='Largest of192/128/64 fitting 1.2*training-bank timing*n/8+300 <= remaining-300; no test outcomes.',
        backbone_frozen=True, upstream_encoder_frozen=True, baseline=MODEL+'::Fixed_512_batch_8',
        primary_rule='Head chosen by new-question OOF token-budget frontier area; positive price chosen for OOF MC accuracy >= Fixed512 and lowest predicted wall+latency, else max MC accuracy then lower cost. No test outcome use.',
        scope='One new independent confirmation cohort; old evaluation outcomes are not training labels or pooled scores.')
    REGISTRY.write_text(json.dumps(reg, indent=2)+'\n')
    prior = json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
    (ART/'AUTHORIZATION.json').write_text(json.dumps(dict(authorized_cumulative_planning_ceiling_usd=70.,
        prior_closed_conservative_planning_usd=prior, remaining_planning_allowance_usd=70-prior,
        basis='User explicitly raised cumulative budget to USD70 and authorized continued training/evaluation toward equal-cost accuracy and equal-accuracy resource gains.',
        allowance_reset=False, success_not_guaranteed=True, further_stage_authorized=False), indent=2)+'\n')
    return reg


if __name__ == '__main__': print(json.dumps({'registered': len(prepare()['configurations'])}))
