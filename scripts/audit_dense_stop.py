"""Read-only audit of the new paired bank, frozen choices and physical ledgers."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,importlib.util,json,os,random,subprocess,sys
import numpy as np
from scripts.calibrate_dense_stop import records as calibration_records,fit as calibration_fit
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import check_grades,max_numeric_difference
from scripts.audit_joint_v2 import source_check,ledger,checkpoint_pairing
from scripts.audit_batch_study import trace_check
from scripts.collect_dense_stop import contexts
from scripts.cost_latency_metrics import summarize_batches
from scripts.dense_stop_design import ART,OLD,ENCODER,REGISTRY,configurations,evaluation_size,ACTIONS
from scripts.global_gpu_profiles import verify
from scripts.import_advantage_archive import seal_paths
from scripts.measure_dense_stop import select
from scripts.semantic_features import prefix_hash
from scripts.train_dense_stop import validate_paired
from scripts.verify_resource_prices import utc
from scripts.verify_study_source import verify as verify_source
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def official(reader_python=None,reader_path=None,*,splits=('train','test')):
    # Native pyarrow can live in a separate local runtime from NumPy/SciPy.
    # Gold is always re-read from the hash-locked official parquet, not copied
    # from the study's per-question files.
    if not splits or any(split not in ('train','test') for split in splits):
        raise ValueError('Expected official GSM8K splits')
    code="import sys,json,pyarrow.parquet as pq; print(json.dumps({s:pq.read_table('outputs/pinned-gsm8k/'+s+'.parquet').to_pylist() for s in sys.argv[1:]}))"
    env=os.environ.copy()
    if reader_path:env['PYTHONPATH']=reader_path
    raw=subprocess.check_output([reader_python or sys.executable,'-c',code,*splits],env=env)
    return json.loads(raw)


def training(root,gold):
    folder=root/'training';m=json.loads((folder/'manifest.json').read_text());source_check(root,m,'collect_dense_stop.py')
    reg=json.loads(REGISTRY.read_text());items=json.loads((folder/'new-training-items.json').read_text());batches=read_jsonl(folder/'resource-batches.jsonl')
    ids=[r['id'] for r in read_jsonl(REGISTRY.parent/'train128.jsonl')];random.Random(42).shuffle(ids)
    require(m['status']=='complete' and m['uniform_label_repeats']==4 and len(items)==128 and len(batches)==224
        and m['dataset']['sha256']==reg['cohort_sha256']['train128.jsonl']
        and m['dataset']['ids']==ids==[r['state']['problem_id'] for r in items],'Changed complete fitting bank')
    validate_paired(items,batches);h=np.load(folder/'features.npy',allow_pickle=False)
    require(h.shape==(128,1024) and h.dtype==np.float32 and np.isfinite(h).all(),'Invalid frozen fitting features')
    queries=[];delay=0.
    for block in range(16):
        rows=batches[14*block:14*(block+1)]
        require([(b['kind'],b['target_action_id'],b['repeat']) for b in rows]==contexts(block),'Fitting schedule changed')
        for b in rows:
            states=[State.from_dict(q['state']) for q in b['queries']]
            require(b['block_index']==block and [s.problem_id for s in states]==ids[8*block:8*(block+1)],'Fitting block differs')
            require(b['feature_stage']['prefix_sha256']==[prefix_hash(s) for s in states]
                and b['feature_stage']['gpu_forward_calls']==1,'Changed fitting feature prefixes')
            expected=[]
            for q in b['queries']:expected+=ledger(q,repeat=b['repeat'],deployment=False);queries.append(q)
            delay=max(delay,trace_check(b,expected))
    count=check_grades([{'state':q['state']} for q in queries],[q['action_record'] for q in queries],gold,'numeric_v2')
    require(m['counts']==dict(queries=1792,batches=224,errors=0),'Fitting counters differ')
    return dict(questions=128,paired_repeats=4,graded_requests=count,maximum_trace_delay=delay)


def measurement(root,name,models,gold,expected_cost_sha=None,*,registry=REGISTRY,definitions=None):
    folder=root/name;m=json.loads((folder/'manifest.json').read_text());source_check(root,m,'measure_dense_stop.py')
    registry=Path(registry);reg=json.loads(registry.read_text());n=len(m['dataset']['ids']);bank={'timing8':'timing8.jsonl','calibration':'cal32.jsonl'}.get(name,f'test{n}.jsonl')
    role={'timing8':'timing','calibration':'calibration','test':'test'}[name]
    require(m['status']=='complete' and m['purpose']=='dense_stop_measurement' and m['role']==role
        and m['dataset']['sha256']==reg['cohort_sha256'][bank] and m['source_registry_sha256']==digest(registry),'Changed measurement role/bank')
    ids=[r['id'] for r in read_jsonl(registry.parent/bank)];random.Random(42).shuffle(ids)
    require(ids==m['dataset']['ids']==m['evaluated_question_ids'],'Changed common question order')
    cells=list(definitions if definitions is not None else configurations())
    if name=='calibration':cells=[c for c in cells if c['family']=='dense_stop' and c['objective']=='joint' and c['price'] in (.025,.12,.34)]
    cells=sorted(cells,key=lambda c:c['configuration_id']);require(m['configurations']==cells,'Changed registered policy grid')
    paths=dict(head=root/'model/head.json',cost=root/'model/resource-model.json',means=root/'model/mean-gains.json',
        previous=OLD/'model/head.json',previous_cost=OLD/'model/resource-model.json')
    hashes={k:digest(p) for k,p in paths.items()}
    if expected_cost_sha:hashes['cost']=expected_cost_sha
    require(m['model_sha256']==hashes
        and m['upstream_weights_sha256']==digest(ENCODER/'adapter_and_head.safetensors'),'Frozen measurement model changed')
    batches=[];queries=[];delta=delay=0.
    for cell in cells:
        d=folder/cell['name'];choices=read_jsonl(d/'states.jsonl');records=read_jsonl(d/'batches.jsonl')
        mapping={(r['batch_id'],r['state_id']):r for r in choices};uses=cell['family']!='fixed'
        features=np.load(d/'features.npy',allow_pickle=False) if uses else None;seen=[]
        require(len(mapping)==len(choices)==n and len(records)==n//8,'Lost choice or batch')
        if uses:require(features.shape==(n,1024) and features.dtype==np.float32 and np.isfinite(features).all(),'Changed paid features')
        for block,b in enumerate(records):
            qs=b['queries'];states=[State.from_dict(q['state']) for q in qs];f=b['feature_stage'];bid=f'block{block}:{cell["name"]}:0'
            require(b['batch_id']==bid and b['block_index']==block and b['configuration']==cell and b['status']=='complete'
                and b['configuration_id']==cell['configuration_id'] and b['actual_batch_size']==8 and b['requested_batch_size']==8
                and b['gpu_count']==1 and not b['fixture_only'] and b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines']
                and [s.problem_id for s in states]==ids[8*block:8*(block+1)],'Changed deployment batch')
            hidden=[];expected=[]
            for s,q in zip(states,qs):
                choice=mapping.pop((bid,s.id));require(choice['state']==q['state'] and choice['decision']==q['decision']
                    and choice['configuration_id']==cell['configuration_id'] and not choice['fixture_only'],'Unsealed deployment choice')
                expected+=ledger(q);queries.append(q)
                if uses:
                    index=q['decision']['feature_index'];require(type(index) is int and 0<=index<n,'Invalid feature index');seen.append(index);v=features[index]
                    require(hashlib.sha256(v.tobytes()).hexdigest()==q['decision']['feature_vector_sha256'],'Feature vector changed')
                    hidden.append(v)
            if uses:require(f['prefix_sha256']==[prefix_hash(s) for s in states] and f['gpu_forward_calls']==1,'Paid encoding differs')
            else:require(f['wall_seconds']==0 and f['gpu_forward_calls']==0,'Fixed policy paid undisclosed encoder')
            aa,budgets,values,resources,meta=select(cell,states,np.asarray(hidden) if uses else np.zeros((8,1024),np.float32),models,b['prefix_stage_wall_seconds'],f['wall_seconds'])
            require(aa==[q['decision']['action_id'] for q in qs] and budgets==[q['decision']['budget'] for q in qs],'Saved actions do not replay')
            for q in qs:
                delta=max(delta,max_numeric_difference(resources,q['decision']['predicted_resources']),max_numeric_difference(meta,q['decision']['joint_metadata']))
            if uses:
                delta=max(delta,max_numeric_difference(values,[q['decision']['predictions'] for q in qs]))
            elapsed=(utc(b['completed_at_utc'])-utc(b['admitted_at_utc'])).total_seconds()
            require(abs(elapsed-b['wall_seconds'])<.1 and b['wall_seconds']+1e-6>=max(q['latency_seconds'] for q in qs),'Changed batch clocks')
            require(min(q['latency_seconds'] for q in qs)+1e-6>=b['prefix_stage_wall_seconds']+f['wall_seconds']+b['controller_stage_wall_seconds'],'Shared paid stages omitted')
            delay=max(delay,trace_check(b,expected));batches.append(b)
        require(not mapping and (not uses or sorted(seen)==list(range(n))),'Unmatched choices/features')
    shuffled=list(definitions if definitions is not None else configurations())
    if name=='calibration':shuffled=[c for c in shuffled if c['family']=='dense_stop' and c['objective']=='joint' and c['price'] in (.025,.12,.34)]
    random.Random(42).shuffle(shuffled)
    expected_order=[]
    for block in range(n//8):
        rotation=7*block%len(shuffled)
        expected_order.extend(f'block{block}:{c["name"]}:0' for c in shuffled[rotation:]+shuffled[:rotation])
    require([b['batch_id'] for b in sorted(batches,key=lambda b:utc(b['admitted_at_utc']))]==expected_order,'Counterbalanced order changed')
    require(delta<1e-6,'Decision forecasts/calibration do not reproduce')
    grades=check_grades([{'state':q['state']} for q in queries],[q['action_record'] for q in queries],gold,'numeric_v2')
    require(m['counts']==dict(queries=n*len(cells),batches=n//8*len(cells),errors=0),'Measurement counters differ')
    return batches,dict(questions=n,role='fresh_small_pilot' if n==32 and name=='test' else m['role'],
        configurations=len(cells),requests=grades,maximum_prediction_delta=delta,maximum_trace_delay=delay)


def calibration(root,models,gold):
    report=json.loads((root/'model/ON_POLICY_CALIBRATION.json').read_text())
    cost=json.loads(json.dumps(models['cost']));cost.pop('plan_calibration',None)
    before_sha=hashlib.sha256((json.dumps(cost,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
    require(before_sha==report['model_before_sha256'],'Pre-calibration resource model changed')
    raw_models={**models,'cost':cost}
    batches,result=measurement(root,'calibration',raw_models,gold,before_sha)
    # Original runner concatenates configuration files in sorted-manifest order.
    x,y,p,blocks=calibration_records(batches);held=np.empty_like(y)
    require(len(x)==12 and len(set(blocks))==4,'Changed resource calibration size')
    for block in sorted(set(blocks)):
        mask=blocks==block;coef=calibration_fit(x[~mask],(y-p)[~mask]);held[mask]=np.maximum(.001,p[mask]+x[mask]@coef)
    before=np.sqrt(np.mean((p-y)**2,axis=0));after=np.sqrt(np.mean((held-y)**2,axis=0))
    accepted=bool((after<=before).all() and after[0]<=.95*before[0]);coef=calibration_fit(x,y-p)
    reproduced=dict(status='complete',accepted=accepted,question_blocks=4,measured_batches=12,
        before_rmse=before.tolist(),held_block_rmse=after.tolist(),coefficients=coef.tolist(),
        model_before_sha256=before_sha,source_sha256=digest('scripts/calibrate_dense_stop.py'),
        calibration_manifest_sha256=digest(root/'calibration/manifest.json'),correctness_fields_used=False,gain_or_primary_refit=False,
        scope='Resource-only calibration on disjoint development questions. Small grouped validation, not a future coverage or physical-cost guarantee.')
    delta=max_numeric_difference(reproduced,report);require(delta<1e-6,'Resource calibration does not reproduce')
    if accepted:cost['plan_calibration']=dict(coefficients=coef.tolist(),features=['intercept','one_minus_plan_concentration'],ridge=10.)
    require(max_numeric_difference(cost,models['cost'])<1e-6,'Saved resource correction changed')
    return {**result,'accepted':accepted,'maximum_calibration_delta':delta,'correctness_used_for_calibration':False}


def audit(public,seal_commit,reader_python=None,reader_path=None):
    public=Path(public);root=public/'run';reg=json.loads(REGISTRY.read_text());commit=(public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require((root/'exit_code.txt').read_text().strip()=='0','Guest did not complete')
    complete=json.loads((root/'completed.json').read_text());require(complete['status']=='complete','No complete fresh confirmation')
    for p in seal_paths(public):
        saved=subprocess.check_output(['git','show',seal_commit+':'+p.as_posix()])
        require(hashlib.sha256(saved).hexdigest()==digest(p),'Model/choice seal changed')
    for path,sha in reg['fitting_input_sha256'].items():require(digest(path)==sha,'Frozen old fitting input changed')
    for split,sha in reg['dataset_sha256'].items():require(digest(f'outputs/pinned-gsm8k/{split}.parquet')==sha,'Official snapshot changed')
    freeze=json.loads((root/'MODEL_FREEZE.json').read_text())['sha256']
    require(all(digest(root/'model'/p)==sha for p,sha in freeze.items()),'Test model differs from pretest freeze')
    primary=json.loads((root/'model/PRIMARY_LOCK.json').read_text())
    require(not primary['fresh_outcomes_used'] and not primary['encoder_modified'] and not primary['solver_modified'],'Invalid fitting declaration')
    models={k:json.loads(p.read_text()) for k,p in dict(head=root/'model/head.json',cost=root/'model/resource-model.json',means=root/'model/mean-gains.json',previous=OLD/'model/head.json',previous_cost=OLD/'model/resource-model.json').items()}
    source_integrity=verify_source(public)
    gold=official(reader_python,reader_path);fit=training(root,gold);cal=calibration(root,models,gold)
    timing_batches,timing=measurement(root,'timing8',models,gold);batches,test=measurement(root,'test',models,gold)
    lock=json.loads((root/'EVALUATION_LOCK.json').read_text())
    require(evaluation_size(lock['timing_seconds'],lock['remaining_seconds'])==lock['questions']==test['questions'],'Test size was not timing-only')
    mfit=json.loads((root/'training/manifest.json').read_text());meval=json.loads((root/'test/manifest.json').read_text())
    require(not set(mfit['dataset']['ids'])&set(meval['dataset']['ids']),'Train/test ID overlap')
    price=verify(json.loads((ART/'PRICE_SNAPSHOT.json').read_text()),json.loads((ART/'ALLOCATED_PROFILE.json').read_text())['price']['region'],'g2-standard-4','nvidia-l4')
    summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour'])
    baseline='Qwen/Qwen3-0.6B::Fixed_512_batch_8';primary_id=primary['primary_configuration']
    pairing=checkpoint_pairing(batches,primary_id,baseline)
    hashes={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file()}
    return dict(status='passed',raw_files_rewritten=False,fixture_only=False,executed_source_commit=commit,choice_seal_commit=seal_commit,
        source_integrity=source_integrity,training=fit,calibration=cal,timing=timing,test=test,price=price,summary=summary,primary_configuration=primary_id,primary_baseline=baseline,
        secondary_baselines=['Qwen/Qwen3-0.6B::ConfidenceStop80_batch_8','Qwen/Qwen3-0.6B::MeanGain_price_0.1_batch_8'],
        checkpoint_pairing=pairing,raw_file_sha256=hashes,source_sha256=digest(__file__),
        full_encoder_rerun_locally=False,scope='Official grading, complete tokens, frozen decision and physical ledger reproduction. Full GPU encoder forward is not rerun locally; head fitting reproduction is a separate validation.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('public','seal-commit','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--arrow-python');p.add_argument('--arrow-pythonpath');a=p.parse_args()
    r=audit(a.public,a.seal_commit,a.arrow_python,a.arrow_pythonpath);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=r['status'],requests=r['test']['requests'],training_requests=r['training']['graded_requests'])))
