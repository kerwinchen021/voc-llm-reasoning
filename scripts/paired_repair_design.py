"""Prospective fixed-recipe representation study under the same USD80 cap."""
from pathlib import Path
import hashlib,json,math
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import MODEL,PRICES,ACTIONS

ART=Path('artifacts/paired-repair-20261113')
REGISTRY=Path('examples/cohorts/paired-repair-20261113/manifest.json')
PREVIOUS=Path('artifacts/dense-stop-20261113')
MAX_PROVIDER_SECONDS=18000


def configurations():
    rows=[]
    def add(name,family,**kw):
        name+='_batch_8';rows.append(dict(name=name,configuration_id=MODEL+'::'+name,family=family,batch_size=8,**kw))
    for n in (0,128,256,384,512,768,1024,1280,1536):add(f'Fixed_{n}','fixed',budget=n)
    for t in (.7,.8,.9):add(f'ConfidenceStop{round(100*t)}','confidence',threshold=t)
    for t in (.7,.8,.9):add(f'ConfidenceLong{round(100*t)}','confidence',threshold=t,reference_action_id='CONTINUE1536')
    add('MeanGain_price_0.1','mean_control',price=.1,objective='tokens')
    prior=json.loads((PREVIOUS/'run/model/PRIMARY_LOCK.json').read_text())
    add('PreviousDenseStop_price_'+f"{prior['primary_price']:g}",'previous',price=prior['primary_price'],objective='tokens')
    add('PairedRepair_price_0','accuracy_control',price=0.,objective='tokens')
    for objective in ('tokens','joint'):
        for price in (PRICES if objective=='tokens' else (.025,.12,.34)):
            add(f'PairedRepair_{objective}_price_{price:g}','paired_repair',price=price,objective=objective)
    require(len(rows)==31,'Changed paired repair grid');return rows


def guard(prior,hourly=1.1):
    require(math.isfinite(prior) and 69.59186373246075<prior<80 and 1<=hourly<=1.1,'Invalid closed prior/rate')
    reserve=.6;seconds=min(MAX_PROVIDER_SECONDS,math.floor((80-prior-reserve)/hourly*3600)-180)
    require(seconds>=10000,'No protected complete representation study fits the remaining USD80 allowance')
    return dict(prior_closed_planning_usd=prior,project_total_limit_usd=80.,allowance_reset=False,
        hourly_guard_usd=hourly,storage_network_shutdown_reserve_usd=reserve,
        provider_seconds_limit=seconds,guest_seconds_limit=seconds-600,shutdown_compute_cushion_seconds=180,
        worst_cumulative_planning_usd=prior+reserve+(seconds+180)*hourly/3600)


def prepare():
    import pyarrow.parquet as pq
    require(not REGISTRY.exists(),'Never replace a prepared cohort registry')
    exclusions=set();ids=set();sources={}
    for p in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(p)]=digest(p)
        for r in (json.loads(x) for x in p.read_text().splitlines()):
            if 'question' in r:exclusions.add(' '.join(r['question'].split()))
            if 'id' in r:ids.add(r['id'])
    for p in sorted(Path('artifacts').rglob('states.jsonl')):
        sources[str(p)]=digest(p)
        for line in p.read_text().splitlines():
            r=json.loads(line);r=r.get('state',r)
            if 'problem_id' in r:ids.add(r['problem_id'])
            if 'question' in r:exclusions.add(' '.join(r['question'].split()))
    for p in sorted(Path('artifacts').rglob('manifest.json')):
        r=json.loads(p.read_text())
        if r.get('dataset',{}).get('ids'):ids.update(r['dataset']['ids']);sources[str(p)]=digest(p)
    def bank(split,n):
        records=pq.read_table(f'outputs/pinned-gsm8k/{split}.parquet').to_pylist();result=[]
        order=sorted(range(len(records)),key=lambda i:hashlib.sha256(('paired-repair-20261113:'+split+':'+records[i]['question']).encode()).hexdigest())
        for i in order:
            r=records[i];pid=f'gsm8k:{split}:{i}';key=' '.join(r['question'].split())
            if pid in ids or key in exclusions:continue
            result.append(dict(id=pid,question=r['question'],answer=r['answer'].rsplit('####',1)[1].strip(),grader='numeric_v2'))
            ids.add(pid);exclusions.add(key)
            if len(result)==n:return result
        raise ValueError('Insufficient genuinely unused questions')
    original=Path('examples/cohorts/dense-stop-20261113/train128.jsonl');training=[json.loads(x) for x in original.read_text().splitlines()]
    calibration=bank('train',32);test=bank('test',64)
    REGISTRY.parent.mkdir(parents=True);ART.mkdir(parents=True,exist_ok=True);banks={};configs={}
    for name,rows in [('train128',training),('timing8',training[:8]),('cal32',calibration),('test32',test[:32]),('test64',test)]:
        p=REGISTRY.parent/(name+'.jsonl');p.write_text(''.join(json.dumps(r)+'\n' for r in rows));banks[p.name]=digest(p)
        data=json.loads(Path('configs/dense_stop_train128_data.json').read_text());data.update(name='paired-repair-'+name,purpose='evaluation' if name.startswith('test') else 'development')
        data['data'].update(split='test' if name.startswith('test') else 'train',path='../'+str(p))
        q=Path('configs/paired_repair_'+name+'_data.json');q.write_text(json.dumps(data,indent=2)+'\n');configs[str(q)]=digest(q)
        spec=json.loads(Path('configs/dense_stop_train128.json').read_text());spec['run_config']=q.name
        q=Path('configs/paired_repair_'+name+'.json');q.write_text(json.dumps(spec,indent=2)+'\n');configs[str(q)]=digest(q)
    original_items=PREVIOUS/'run/training/new-training-items.json'
    registry=dict(status='prospective_preparation_only',new_paid_gpu_stage_started=False,project_total_limit_usd=80.,allowance_reset=False,
        original_training_sha256={str(p):digest(p) for p in [original_items,PREVIOUS/'run/training/resource-batches.jsonl',PREVIOUS/'run/training/features.npy',PREVIOUS/'run/model/PRIMARY_LOCK.json']},
        cohort_sha256=banks,config_sha256=configs,excluded_sources_sha256=sources,
        dataset_sha256={s:digest(f'outputs/pinned-gsm8k/{s}.parquet') for s in ('train','test')},
        configurations=configurations(),actions=list(ACTIONS),optional_long_action='CONTINUE1536',old_fitting_questions=896,new_question_count=128,
        warm_start='Frozen640-question risk LoRA; last output layer reset for new repair/harm roles; acting Qwen3-0.6B frozen.',
        fixed_training_recipe=dict(epochs=4,folds=4,final_seed=542,old_weight=.25,adapter_lr=1e-4,head_lr=5e-4),
        actual_conditional_training_sources='384 old questions with real two-repeat pairs plus128 questions with real four-repeat pairs;512 aggregate-only old questions contribute no invented joint labels.',
        decision_rule='Train one four-repeat three-action representation recipe. If OOF same-token advantage over complete available development controls >=2pp, retain it. Otherwise, if the deadline safely allows, measure CONTINUE1536 at the original paired seeds0..3 plus two real mixed contexts per block (768 new requests), add this bounded long action and refit the same representation recipe. If both fail, archive/stop without a fresh test.',
        primary_rule='Positive token price with minimum full tokens among OOF points reaching Fixed512 MC quality; otherwise highest MC quality, then fewer full tokens.',
        calibration_rule='32 fresh development questions at joint prices0.025/0.12/0.34, resource fields only. Existing grouped correction acceptance rule unchanged.',
        evaluation_rule='31-policy timing on8 training questions; largest64/32 fresh bank fitting1.25 timing safety factor and export margins. All18 controls remain;10 token prices and3 joint prices reserve more budget for new questions. No test accuracy used.',
        budget_rule='Do not start before original allocation is confirmed stopped, archive verified, and carried planning is closed. Reconfigure provider deadline before resuming at most that single self-created L4 VM; independent guest poweroff600s earlier. No original VM/disk may be changed.',
        current_dense_test_outcomes_read=False,source_sha256=digest(__file__),
        scope='Prepared using training-only negative evidence. Not a claim of authorization for money beyondUSD80, performance improvement, a new held-out result, or completed GPU training.')
    REGISTRY.write_text(json.dumps(registry,indent=2)+'\n');return registry


if __name__=='__main__':print(json.dumps({'prepared_configurations':len(prepare()['configurations'])}))
