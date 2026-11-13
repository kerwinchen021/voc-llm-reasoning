"""Independent frozen-policy confirmation; no new labels or controller fitting."""
from pathlib import Path
import ast,hashlib,json,math,shutil,subprocess
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import configurations as dense_cells,input_paths,ENCODER,OLD

ART=Path('artifacts/frozen-dense-confirm-20261113')
REGISTRY=Path('examples/cohorts/frozen-dense-confirm-20261113/manifest.json')
FIRST=Path('artifacts/dense-stop-20261113')
PARENT=Path('artifacts/repair-long-rescue-20261113')
PRIMARY='Qwen/Qwen3-0.6B::DenseStop_joint_price_0.12_batch_8'
MODEL_FILES=('head.json','resource-model.json','mean-gains.json','PRIMARY_LOCK.json')


def configurations():
    rows=[c for c in dense_cells() if c['family']!='dense_stop' or c['objective']=='joint' and c['price'] in (.085,.12,.17)
        or c['objective']=='tokens' and c['price']==.04]
    require(len(rows)==19 and sum(c['family']=='dense_stop' for c in rows)==4,'Keep all15 original controls and four fixed candidates')
    return rows


def guard(prior,hourly=1.1):
    require(math.isfinite(prior) and 77.42589151023853<=prior<80 and 1<=hourly<=1.1,'Invalid carried confirmation allowance')
    reserve=.25;seconds=math.floor((80-prior-reserve)/hourly*3600)-180
    require(seconds>=6000,'No complete protected confirmation fits')
    return dict(prior_closed_planning_usd=prior,project_total_limit_usd=80.,allowance_reset=False,hourly_guard_usd=hourly,
        storage_network_shutdown_reserve_usd=reserve,provider_seconds_limit=seconds,guest_seconds_limit=seconds-600,
        shutdown_compute_cushion_seconds=180,worst_cumulative_planning_usd=prior+reserve+(seconds+180)*hourly/3600)


def prepare():
    require(not REGISTRY.exists(),'Never replace confirmation registration')
    source=Path('examples/cohorts/paired-repair-20261113');original=json.loads((source/'manifest.json').read_text())
    require(json.loads((PARENT/'run/completed.json').read_text())['fresh_questions']==0,'Prospective bank was already evaluated')
    require(not (PARENT/'run/test').exists() and not (PARENT/'run/calibration').exists(),'No parent serving outcomes may have consumed this bank')
    REGISTRY.parent.mkdir(parents=True);ART.mkdir(exist_ok=True);banks={};configs={}
    for name in ('timing8','test32','test64'):
        p=REGISTRY.parent/(name+'.jsonl');shutil.copyfile(source/(name+'.jsonl'),p);banks[p.name]=digest(p)
        require(banks[p.name]==original['cohort_sha256'][p.name],'New cohort differs from the fixed unused prospective bank')
        data=json.loads(Path('configs/paired_repair_'+name+'_data.json').read_text());data['name']='frozen-dense-confirm-'+name;data['data']['path']='../'+str(p)
        q=Path('configs/frozen_dense_confirm_'+name+'_data.json');q.write_text(json.dumps(data,indent=2)+'\n');configs[str(q)]=digest(q)
        spec=json.loads(Path('configs/paired_repair_'+name+'.json').read_text());spec['run_config']=q.name
        q=Path('configs/frozen_dense_confirm_'+name+'.json');q.write_text(json.dumps(spec,indent=2)+'\n');configs[str(q)]=digest(q)
    first_commit=(FIRST/'EXECUTED_SOURCE_COMMIT').read_text().strip();original_source=json.loads((FIRST/'SOURCE_BUNDLE.json').read_text())['file_sha256'];core={}
    names=['scripts/collect_advantage.py','scripts/measure_lora_study.py','scripts/measure_batch_voc.py','scripts/continuous_backend.py',
        'scripts/dense_stop_policy.py','scripts/advantage_models.py','scripts/advantage_policy.py','scripts/lora_value_math.py',
        'scripts/semantic_features.py','scripts/joint_actions_v2.py']
    names += [p for p in original_source if p.startswith(('voc_controller/','voc_baseline/')) and p.endswith('.py')]
    names += ['scripts/train_dense_stop.py','scripts/train_advantage_voc.py']
    for p in names:core[p]=digest(p);require(core[p]==original_source[p],'Frozen inference helper changed: '+p)
    def selector(data):return ast.dump(next(n for n in ast.parse(data).body if isinstance(n,ast.FunctionDef) and n.name=='select'),include_attributes=False)
    old=subprocess.check_output(['git','show',first_commit+':scripts/measure_dense_stop.py'],text=True)
    now=Path('scripts/measure_dense_stop.py').read_text();require(selector(old)==selector(now),'Original policy selector changed')
    frozen={str(FIRST/'run/model'/name):digest(FIRST/'run/model'/name) for name in MODEL_FILES}
    for p in (ENCODER/'adapter_and_head.safetensors',ENCODER/'controller.json',OLD/'model/head.json',OLD/'model/resource-model.json'):frozen[str(p)]=digest(p)
    rows=configurations();timing=[]
    for c in rows:
        p=FIRST/'run/timing8'/c['name']/'batches.jsonl';b=json.loads(p.read_text());timing.append(dict(path=str(p),sha256=digest(p),seconds=b['wall_seconds']))
    r=dict(status='prospective_frozen_confirmation',primary_configuration=PRIMARY,configurations=rows,cohort_sha256=banks,config_sha256=configs,
        dataset_sha256=original['dataset_sha256'],source_prospective_registry_sha256=digest(source/'manifest.json'),
        original_fitting_source_commit=first_commit,unchanged_inference_sha256=core,unchanged_selector_ast_sha256=hashlib.sha256(selector(now).encode()).hexdigest(),
        frozen_policy_input_sha256=frozen,prior_training_timing=timing,
        prior_subset_timing_seconds=sum(x['seconds'] for x in timing),
        selection_basis='Primary joint0.12 chosen from the previously opened Dense64 exploratory grid. Joint0.085/0.17 and original token0.04 are fixed secondaries; no new-question outcomes inspected.',
        evaluation_rule='All19 configurations on8 training timing questions; largest64/32 untouched prospective test bank fitting1.25x timing plus600s export margins. No accuracy-dependent sample size.',
        no_new_training=True,no_new_cost_calibration=True,no_solver_or_value_weight_changes=True,prospective_bank_unused=True,
        budget_ceiling_usd=80.,allowance_reset=False,
        scope='Independent confirmation of a previously selected exploratory policy, not an efficiency result for the rejected new repair models. Cohorts stay separate; all15 original controls remain.')
    REGISTRY.write_text(json.dumps(r,indent=2)+'\n');return r


def source_paths():
    return ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts','docs/FROZEN_DENSE_CONFIRMATION_PROTOCOL.md',
        str(ART/'AUTHORIZATION.json'),str(ART/'PRICE_SNAPSHOT.json'),str(ART/'REGISTRATION.json'),str(PARENT/'FINAL_ALLOCATION.json'),
        str(PARENT/'MODEL_BACKUP_VERIFIED.json'),*[str(FIRST/'run/model'/name) for name in MODEL_FILES],*map(str,input_paths())]


if __name__=='__main__':print(json.dumps({'prepared_configurations':len(prepare()['configurations'])}))
