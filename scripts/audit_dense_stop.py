"""Read-only audit of the new paired bank, frozen choices and physical ledgers."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,importlib.util,json,os,random,subprocess,sys
import numpy as np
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
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def official(reader_python=None,reader_path=None):
    # Native pyarrow can live in a separate local runtime from NumPy/SciPy.
    # Gold is always re-read from the hash-locked official parquet, not copied
    # from the study's per-question files.
    code="import json,pyarrow.parquet as pq; print(json.dumps({s:pq.read_table('outputs/pinned-gsm8k/'+s+'.parquet').to_pylist() for s in ('train','test')}))"
    env=os.environ.copy()
    if reader_path:env['PYTHONPATH']=reader_path
    raw=subprocess.check_output([reader_python or sys.executable,'-c',code],env=env)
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


def measurement(root,name,models,gold):
    folder=root/name;m=json.loads((folder/'manifest.json').read_text());source_check(root,m,'measure_dense_stop.py')
    reg=json.loads(REGISTRY.read_text());n=len(m['dataset']['ids']);bank='timing8.jsonl' if name=='timing8' else f'test{n}.jsonl'
    require(m['status']=='complete' and m['purpose']=='dense_stop_measurement' and m['role']==('timing' if name=='timing8' else 'test')
        and m['dataset']['sha256']==reg['cohort_sha256'][bank] and m['source_registry_sha256']==digest(REGISTRY),'Changed measurement role/bank')
    ids=[r['id'] for r in read_jsonl(REGISTRY.parent/bank)];random.Random(42).shuffle(ids)
    require(ids==m['dataset']['ids']==m['evaluated_question_ids'],'Changed common question order')
    cells=sorted(configurations(),key=lambda c:c['configuration_id']);require(m['configurations']==cells,'Changed35-policy grid')
    paths=dict(head=root/'model/head.json',cost=root/'model/resource-model.json',means=root/'model/mean-gains.json',
        previous=OLD/'model/head.json',previous_cost=OLD/'model/resource-model.json')
    require(m['model_sha256']=={k:digest(p) for k,p in paths.items()}
        and m['upstream_weights_sha256']==digest(ENCODER/'adapter_and_head.safetensors'),'Frozen measurement model changed')
    batches=[];queries=[];delta=delay=0.
    for cell in cells:
        d=folder/cell['name'];choices=read_jsonl(d/'states.jsonl');records=read_jsonl(d/'batches.jsonl')
        mapping={(r['batch_id'],r['state_id']):r for r in choices};uses=cell['family']!='fixed'
        features=np.load(d/'features.npy',allow_pickle=False) if uses else None
        require(len(mapping)==len(choices)==n and len(records)==n//8,'Lost choice or batch')
        if uses:require(features.shape==(n,1024) and features.dtype==np.float32 and np.isfinite(features).all(),'Changed paid features')
        for block,b in enumerate(records):
            qs=b['queries'];states=[State.from_dict(q['state']) for q in qs];f=b['feature_stage'];bid=f'block{block}:{cell["name"]}:0'
            require(b['batch_id']==bid and b['block_index']==block and b['configuration']==cell and b['status']=='complete'
                and b['actual_batch_size']==8 and b['requested_batch_size']==8 and b['gpu_count']==1 and not b['fixture_only']
                and [s.problem_id for s in states]==ids[8*block:8*(block+1)],'Changed deployment batch')
            hidden=[];expected=[]
            for s,q in zip(states,qs):
                choice=mapping[(bid,s.id)];require(choice['state']==q['state'] and choice['decision']==q['decision'],'Unsealed deployment choice')
                expected+=ledger(q);queries.append(q)
                if uses:
                    index=q['decision']['feature_index'];v=features[index]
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
            delay=max(delay,trace_check(b,expected));batches.append(b)
    require(delta<1e-6,'Decision forecasts/calibration do not reproduce')
    grades=check_grades([{'state':q['state']} for q in queries],[q['action_record'] for q in queries],gold,'numeric_v2')
    require(m['counts']==dict(queries=n*35,batches=n//8*35,errors=0),'Measurement counters differ')
    return batches,dict(questions=n,role='fresh_small_pilot' if n==32 and name=='test' else m['role'],
        configurations=35,requests=grades,maximum_prediction_delta=delta,maximum_trace_delay=delay)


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
    gold=official(reader_python,reader_path);fit=training(root,gold)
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
        training=fit,timing=timing,test=test,price=price,summary=summary,primary_configuration=primary_id,primary_baseline=baseline,
        secondary_baselines=['Qwen/Qwen3-0.6B::ConfidenceStop80_batch_8','Qwen/Qwen3-0.6B::MeanGain_price_0.1_batch_8'],
        checkpoint_pairing=pairing,raw_file_sha256=hashes,source_sha256=digest(__file__),
        full_encoder_rerun_locally=False,scope='Official grading, complete tokens, frozen decision and physical ledger reproduction. Full GPU encoder forward is not rerun locally; head fitting reproduction is a separate validation.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('public','seal-commit','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--arrow-python');p.add_argument('--arrow-pythonpath');a=p.parse_args()
    r=audit(a.public,a.seal_commit,a.arrow_python,a.arrow_pythonpath);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=r['status'],requests=r['test']['requests'],training_requests=r['training']['graded_requests'])))
