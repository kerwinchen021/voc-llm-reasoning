"""Prospective restricted-action study with the carried cumulative USD80 cap."""
from pathlib import Path
import hashlib
import json
import math
from scripts.audit_compare_study import digest, require

ART = Path('artifacts/dense-stop-20261113')
REGISTRY = Path('examples/cohorts/dense-stop-20261113/manifest.json')
PREVIOUS = Path('artifacts/stop-gain-lora-20261112')
ENCODER = Path('artifacts/restart-risk-20261111/run/model')
OLD = Path('artifacts/advantage-voc-20261112/run')
MODEL = 'Qwen/Qwen3-0.6B'
ACTIONS = ('STOP', 'CONTINUE128', 'CONTINUE512')
PRICES = (.015, .025, .04, .06, .085, .12, .17, .24, .34, .48)
KINDS = ('ridge100', 'full_ridge1000')


def configurations():
    rows=[]
    def add(name, family, **kwargs):
        name += '_batch_8'
        rows.append(dict(name=name, configuration_id=MODEL+'::'+name,
            family=family, batch_size=8, **kwargs))
    for n in (0,128,256,384,512,768,1024,1280,1536):
        add(f'Fixed_{n}', 'fixed', budget=n)
    for t in (.7,.8,.9): add(f'ConfidenceStop{round(100*t)}', 'confidence', threshold=t)
    add('MeanGain_price_0.1', 'mean_control', price=.1, objective='tokens')
    add('PreviousAdvantage_price_0.2', 'previous', price=.2)
    add('DenseStop_price_0', 'accuracy_control', price=0., objective='tokens')
    for objective in ('tokens','joint'):
        for price in PRICES:
            add(f'DenseStop_{objective}_price_{price:g}', 'dense_stop', price=price, objective=objective)
    require(len(rows)==35 and len({r['configuration_id'] for r in rows})==35, 'Changed dense grid')
    return rows


def guard(prior, hourly=1.1, failed=0.):
    require(math.isfinite(prior) and abs(prior-69.59186373246075)<1e-9
        and math.isfinite(hourly) and 1 <= hourly <= 1.1
        and math.isfinite(failed) and 0 <= failed < 1., 'Invalid carried expense/rate')
    reserve=.8
    seconds=min(28000, math.floor((80-prior-reserve-failed)/hourly*3600)-180)
    require(seconds>=18000, 'Insufficient budget for registered training and dense measurement')
    return dict(prior_closed_planning_usd=prior, project_total_limit_usd=80.,
        new_stage_allowance_usd=80-prior, storage_network_shutdown_reserve_usd=reserve,
        failed_request_planning_reserve_usd=failed, hourly_guard_usd=hourly,
        provider_seconds_limit=seconds, guest_seconds_limit=seconds-600,
        shutdown_compute_cushion_seconds=180, allowance_reset=False,
        worst_cumulative_planning_usd=prior+reserve+failed+(seconds+180)*hourly/3600)


def evaluation_size(timing_seconds, seconds_left):
    require(math.isfinite(timing_seconds) and timing_seconds>0
        and math.isfinite(seconds_left) and seconds_left>0, 'Invalid timing evidence')
    for n in (64,32):
        if 1.25*timing_seconds*n/8+300 <= seconds_left-300: return n
    return 0


def input_paths():
    return [Path('artifacts/batch-tail-stage-a-20261111/old512-training-items.json'),
        Path('artifacts/batch-tail-stage-a-20261111/run/training/new-training-items.json'),
        Path('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl'),
        OLD/'training/new-training-items.json',OLD/'training/features.npy',
        OLD/'model/old-features.npy',OLD/'model/PRIOR_VALUES.json',
        OLD/'model/head.json',OLD/'model/resource-model.json',
        ENCODER/'controller.json',ENCODER/'adapter_and_head.safetensors',ENCODER/'resource-model.json']


def prepare():
    import pyarrow.parquet as pq
    require(not REGISTRY.exists(), 'Never overwrite registration')
    base=Path('artifacts/batch-tail-stage-a-20261111')
    old=(json.loads((base/'old512-training-items.json').read_text())['items']
        +json.loads((base/'run/training/new-training-items.json').read_text())
        +json.loads((OLD/'training/new-training-items.json').read_text()))
    require(len(old)==896, 'Changed fitting lineage')
    excluded={r['question_key'] for r in old}; ids={r['state']['problem_id'] for r in old}; sources={}
    for path in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(path)]=digest(path)
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if 'question' in r: excluded.add(' '.join(r['question'].split()))
            if 'id' in r: ids.add(r['id'])
    for path in sorted(Path('artifacts').rglob('manifest.json')):
        d=json.loads(path.read_text()); previous=d.get('dataset',{}).get('ids',[])
        if previous: ids.update(previous);sources[str(path)]=digest(path)
    for path in sorted(Path('artifacts').rglob('states.jsonl')):
        sources[str(path)]=digest(path)
        for line in path.read_text().splitlines():
            r=json.loads(line); s=r.get('state',r)
            if 'problem_id' in s: ids.add(s['problem_id'])
            if 'question' in s: excluded.add(' '.join(s['question'].split()))
    def bank(split,count):
        path=Path(f'outputs/pinned-gsm8k/{split}.parquet'); records=pq.read_table(path).to_pylist()
        order=sorted(range(len(records)),key=lambda i:hashlib.sha256(
            ('dense-stop-20261113:'+split+':'+records[i]['question']).encode()).hexdigest())
        result=[]
        for i in order:
            r=records[i];key=' '.join(r['question'].split());pid=f'gsm8k:{split}:{i}'
            if key in excluded or pid in ids:continue
            result.append(dict(id=pid,question=r['question'],answer=r['answer'].rsplit('####',1)[1].strip(),grader='numeric_v2'))
            excluded.add(key);ids.add(pid)
            if len(result)==count:break
        require(len(result)==count,'Insufficient unused questions');return result
    fitting=bank('train',128); calibration=bank('train',32); test=bank('test',64)
    REGISTRY.parent.mkdir(parents=True); ART.mkdir(parents=True,exist_ok=True)
    banks={}; configs={}
    for name,rows in [('train128',fitting),('timing8',fitting[:8]),('cal32',calibration),('test32',test[:32]),('test64',test)]:
        path=REGISTRY.parent/(name+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in rows));banks[path.name]=digest(path)
        data=json.loads(Path('configs/advantage_train256_data.json').read_text())
        data.update(name='dense-stop-'+name,purpose='evaluation' if name.startswith('test') else 'development')
        data['data'].update(split='test' if name.startswith('test') else 'train',path='../'+str(path))
        dst=Path(f'configs/dense_stop_{name}_data.json');dst.write_text(json.dumps(data,indent=2)+'\n');configs[str(dst)]=digest(dst)
        spec=json.loads(Path('configs/advantage_train256.json').read_text());spec.update(run_config=dst.name,repeats=4)
        dst=Path(f'configs/dense_stop_{name}.json');dst.write_text(json.dumps(spec,indent=2)+'\n');configs[str(dst)]=digest(dst)
    prior=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
    require(abs(prior-69.59186373246075)<1e-9,'Closed allocation changed')
    reg=dict(status='registered_before_new_outcomes',old_fitting_questions=896,new_fitting_questions=128,
        train_actions=list(ACTIONS),paired_repeats=4,physical_contexts_per_block=14,
        objective_modes=['tokens','joint'],prices=list(PRICES),head_kinds=list(KINDS),configurations=configurations(),
        cohort_sha256=banks,config_sha256=configs,excluded_sources_sha256=sources,
        fitting_input_sha256={str(p):digest(p) for p in input_paths()},
        dataset_sha256={split:digest(f'outputs/pinned-gsm8k/{split}.parquet') for split in ('train','test')},
        source_sha256=digest(__file__),evaluation_size_rule='Largest64/32 from training-bank35-configuration timing,1.25 safety multiplier; no fresh accuracy use.',
        primary_rule='Choose ridge100/full_ridge1000 by128-question OOF token-frontier area. Among positive token prices with OOF quality>=fixed512 choose lowest tokens; otherwise highest quality then lower tokens. No test-outcome choice.',
        calibration_rule='32 disjoint development questions, three frozen joint prices; use resource fields only to calibrate wall/latency multipliers. Do not refit gains or choose primary from their correctness.',
        historical_test_outcomes_precede_registration=True,official_test_cohorts_unchanged=True,
        scope='One fixed-checkpoint restricted-action data/measurement study. Four paired repeats plus new questions; no claim that dense interpolation creates observations or guarantees improvement.')
    REGISTRY.write_text(json.dumps(reg,indent=2)+'\n')
    (ART/'AUTHORIZATION.json').write_text(json.dumps(dict(authorized_cumulative_planning_ceiling_usd=80.,
        prior_closed_conservative_planning_usd=prior,remaining_planning_allowance_usd=80-prior,
        basis='User explicitly raised the cumulative budget to USD80 and requested continued optimization and more genuinely measured configurations on2026-11-13.',
        allowance_reset=False,further_stage_authorized=False),indent=2)+'\n')
    return reg


if __name__=='__main__':print(json.dumps({'registered':len(prepare()['configurations'])}))
