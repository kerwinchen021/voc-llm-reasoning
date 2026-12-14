"""Read-only audit of a complete independent paired-repair serving study."""
from pathlib import Path
import argparse,hashlib,json,random,subprocess
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.audit_dense_stop import official
from scripts.audit_gain_study import check_grades,max_numeric_difference
from scripts.audit_joint_v2 import source_check,ledger,checkpoint_pairing
from scripts.audit_batch_study import trace_check
from scripts.calibrate_dense_stop import records as cal_records,fit as cal_fit
from scripts.cost_latency_metrics import summarize_batches
from scripts.dense_stop_design import evaluation_size,ENCODER
from scripts.global_gpu_profiles import verify
from scripts.import_advantage_archive import seal_paths
from scripts.measure_paired_repair import paths,select
from scripts.paired_repair_design import REGISTRY,configurations
from scripts.semantic_features import prefix_hash
from scripts.verify_resource_prices import utc
from scripts.verify_study_source import verify as verify_source
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def measure(root,name,models,gold,cost_sha=None):
    folder=root/name;m=json.loads((folder/'manifest.json').read_text());source_check(root,m,'measure_paired_repair.py')
    reg=json.loads(REGISTRY.read_text());n=len(m['dataset']['ids']);role={'timing8':'timing','calibration':'calibration','test':'test'}[name]
    bank={'timing8':'timing8.jsonl','calibration':'cal32.jsonl'}.get(name,f'test{n}.jsonl')
    require(m['status']=='complete' and m['purpose']=='paired_repair_measurement' and m['role']==role
        and m['dataset']['sha256']==reg['cohort_sha256'][bank] and m['source_registry_sha256']==digest(REGISTRY),'Changed complete serving source')
    ids=[r['id'] for r in read_jsonl(REGISTRY.parent/bank)];random.Random(42).shuffle(ids)
    require(m['dataset']['ids']==m['evaluated_question_ids']==ids,'Changed common question order')
    cells=configurations()
    if name=='calibration':cells=[c for c in cells if c['family']=='paired_repair' and c['objective']=='joint' and c['price'] in (.025,.12,.34)]
    cells=sorted(cells,key=lambda c:c['configuration_id']);require(cells==m['configurations'],'Changed registered policy grid')
    hashes={k:digest(p) for k,p in paths(root/'model').items()}
    if cost_sha:hashes['cost']=cost_sha
    require(hashes==m['model_sha256'],'Frozen serving model changed')
    encoders=dict(repair={k:models['repair'][k] for k in ('model_id','revision','adapter_and_head_sha256')},previous={k:json.loads((ENCODER/'controller.json').read_text())[k] for k in ('model_id','revision','adapter_and_head_sha256')})
    require(m['controller_feature_models']==encoders,'Changed encoder weights')
    all_batches=[];queries=[];delta=delay=0.
    for cell in cells:
        sub=folder/cell['name'];choices=read_jsonl(sub/'states.jsonl');batches=read_jsonl(sub/'batches.jsonl');uses=cell['family']!='fixed'
        bykey={(r['batch_id'],r['state_id']):r for r in choices};require(len(bykey)==len(choices)==n and len(batches)==n//8,'Lost or duplicate serving record')
        h=np.load(sub/'features.npy',allow_pickle=False) if uses else None;seen=[]
        if uses:require(h.shape==(n,1024) and h.dtype==np.float32 and np.isfinite(h).all(),'Invalid paid causal features')
        for block,b in enumerate(batches):
            qs=b['queries'];states=[State.from_dict(q['state']) for q in qs];f=b['feature_stage'];bid=f'block{block}:{cell["name"]}:0'
            require(b['batch_id']==bid and b['configuration']==cell and b['configuration_id']==cell['configuration_id'] and b['block_index']==block
                and b['status']=='complete' and b['actual_batch_size']==b['requested_batch_size']==8 and not b['fixture_only'] and b['gpu_count']==1
                and b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines'] and [s.problem_id for s in states]==ids[8*block:8*(block+1)],'Changed serving batch')
            features=[];expected=[]
            for q,s in zip(qs,states):
                c=bykey.pop((bid,s.id));require(c['state']==q['state'] and c['decision']==q['decision'] and c['configuration_id']==cell['configuration_id'] and not c['fixture_only'],'Unsealed action choice')
                expected+=ledger(q);queries.append(q)
                if uses:
                    i=q['decision']['feature_index'];require(type(i) is int and 0<=i<n,'Changed feature index');seen.append(i);features.append(h[i])
                    require(hashlib.sha256(h[i].tobytes()).hexdigest()==q['decision']['feature_vector_sha256'],'Changed feature bytes')
            if uses:
                key='previous' if cell['family']=='previous' else 'repair'
                require(f['gpu_forward_calls']==1 and f['gpu_sequences']==8 and f['shared_frozen_backbone'] and f['controller_encoder']==key
                    and f['adapter_and_head_sha256']==encoders[key]['adapter_and_head_sha256'] and f['prefix_sha256']==[prefix_hash(s) for s in states],'Changed paid encoder')
            else:require(f['wall_seconds']==0 and f['gpu_forward_calls']==0,'Fixed baseline charged hidden features')
            aa,bb,vs,rr,meta=select(cell,states,np.asarray(features) if uses else np.zeros((8,1024),np.float32),models,b['prefix_stage_wall_seconds'],f['wall_seconds'])
            require(aa==[q['decision']['action_id'] for q in qs] and bb==[q['decision']['budget'] for q in qs],'Chosen action does not reproduce')
            for i,q in enumerate(qs):
                for expected_value,actual in [(None if vs is None else vs[i],q['decision']['predictions']),(rr,q['decision']['predicted_resources']),(meta,q['decision']['joint_metadata'])]:
                    delta=max(delta,max_numeric_difference(expected_value,actual))
            elapsed=(utc(b['completed_at_utc'])-utc(b['admitted_at_utc'])).total_seconds()
            require(abs(elapsed-b['wall_seconds'])<.1 and b['wall_seconds']+1e-6>=max(q['latency_seconds'] for q in qs)
                and min(q['latency_seconds'] for q in qs)+1e-6>=b['prefix_stage_wall_seconds']+f['wall_seconds']+b['controller_stage_wall_seconds'],'Paid clock stages excluded')
            delay=max(delay,trace_check(b,expected));all_batches.append(b)
        require(not bykey and (not uses or sorted(seen)==list(range(n))),'Unmatched features/choices')
    require(delta<1e-6,'Serving forecasts differ from frozen model')
    shuffled=configurations()
    if name=='calibration':shuffled=[c for c in shuffled if c['family']=='paired_repair' and c['objective']=='joint' and c['price'] in (.025,.12,.34)]
    random.Random(42).shuffle(shuffled);expected=[]
    for block in range(n//8):
        rotation=7*block%len(shuffled);expected.extend(f'block{block}:{c["name"]}:0' for c in shuffled[rotation:]+shuffled[:rotation])
    ordered=sorted(all_batches,key=lambda b:utc(b['admitted_at_utc']));require([b['batch_id'] for b in ordered]==expected,'Counterbalanced order changed')
    encoder='repair'
    for b in ordered:
        if b['configuration']['family']=='fixed':continue
        wanted='previous' if b['configuration']['family']=='previous' else 'repair'
        require(b['feature_stage']['adapter_switched']==(wanted!=encoder),'Unlogged cache transition');encoder=wanted
    grades=check_grades([{'state':q['state']} for q in queries],[q['action_record'] for q in queries],gold,'numeric_v2')
    require(m['counts']==dict(queries=n*len(cells),batches=n//8*len(cells),errors=0),'Serving counts differ')
    return all_batches,dict(questions=n,configurations=len(cells),requests=grades,maximum_prediction_difference=delta,maximum_trace_delay=delay)


def calibration(root,models,gold):
    report=json.loads((root/'model/ON_POLICY_CALIBRATION.json').read_text());cost=json.loads(json.dumps(models['cost']));cost.pop('plan_calibration',None)
    sha=hashlib.sha256((json.dumps(cost,indent=2)+'\n').encode()).hexdigest();require(sha==report['model_before_sha256'],'Changed pre-calibration model')
    batches,result=measure(root,'calibration',{**models,'cost':cost},gold,sha);x,y,p,blocks=cal_records(batches);held=np.empty_like(y)
    require(len(x)==12 and len(set(blocks))==4,'Changed resource-only calibration size')
    for block in sorted(set(blocks)):
        mask=blocks==block;held[mask]=np.maximum(.001,p[mask]+x[mask]@cal_fit(x[~mask],(y-p)[~mask]))
    before=np.sqrt(np.mean((p-y)**2,0));after=np.sqrt(np.mean((held-y)**2,0));coef=cal_fit(x,y-p);accepted=bool((after<=before).all() and after[0]<=.95*before[0])
    require(report['accepted']==accepted and not report['correctness_fields_used'] and not report['gain_or_primary_refit']
        and np.allclose(report['before_rmse'],before,atol=1e-7) and np.allclose(report['held_block_rmse'],after,atol=1e-7)
        and np.allclose(report['coefficients'],coef,atol=1e-7),'Resource correction does not reproduce')
    if accepted:cost['plan_calibration']=dict(coefficients=coef.tolist(),features=['intercept','one_minus_plan_concentration'],ridge=10.)
    require(max_numeric_difference(cost,models['cost'])<1e-6,'Frozen cost correction differs')
    return {**result,'accepted':accepted,'correctness_used_for_fitting':False}


def audit(public,seal,reader_python=None,reader_path=None):
    public=Path(public);root=public/'run';complete=json.loads((root/'completed.json').read_text())
    require((root/'exit_code.txt').read_text().strip()=='0' and complete['status']=='complete','No complete independent repair measurement')
    for p in seal_paths(public):require(hashlib.sha256(subprocess.check_output(['git','show',seal+':'+p.as_posix()])).hexdigest()==digest(p),'Sealed model or choice changed')
    training=json.loads((public/'TRAINING_AUDIT.json').read_text());require(training['status']=='passed','Audit the trained representation first')
    if complete['selected_branch']=='long':
        long_labels=json.loads((public/'LONG_LABEL_AUDIT.json').read_text())
        require(long_labels['status']=='passed' and long_labels['collection_complete'] and long_labels['persisted_requests']==768,
            'Re-grade the complete long-action bank and token/engine ledgers first')
    else:long_labels=None
    freeze=json.loads((root/'MODEL_FREEZE.json').read_text());require(all(digest(root/'model'/p)==h for p,h in freeze['sha256'].items()),'Pretest model changed')
    shared=json.loads((root/'SHARED_BACKBONE_CHECK.json').read_text());require(shared['status']=='passed' and not shared['test_outcomes_used'],'Shared-encoder compatibility not established')
    source=verify_source(public);gold=official(reader_python,reader_path);models={k:json.loads(p.read_text()) for k,p in paths(root/'model').items()}
    cal=calibration(root,models,gold);_,timing=measure(root,'timing8',models,gold);batches,test=measure(root,'test',models,gold)
    locked=json.loads((root/'EVALUATION_LOCK.json').read_text());require(evaluation_size(locked['timing_seconds'],locked['remaining_seconds'])==locked['questions']==test['questions'],'Fresh size not time-only')
    reg=json.loads(REGISTRY.read_text())
    for split,sha in reg['dataset_sha256'].items():require(digest(f'outputs/pinned-gsm8k/{split}.parquet')==sha,'Official snapshot changed')
    test_ids={q['problem_id'] for b in batches for q in b['queries']};require(not test_ids&set(models['repair']['training_question_ids']),'Question overlap')
    profile=json.loads((public/'ALLOCATED_PROFILE.json').read_text());plan=json.loads((root/'study-plan.json').read_text())
    require(plan['source_commit']==(public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
        and plan['source_archive_sha256']==json.loads((public/'SOURCE_BUNDLE.json').read_text())['archive_sha256']
        and plan['provider_start_epoch']==profile['provider_start_epoch'],'Serving allocation/source does not match this stage')
    price=verify(json.loads((public/'PRICE_SNAPSHOT.json').read_text()),profile['price']['region'],'g2-standard-4','nvidia-l4',profile['zone'])
    primary=json.loads((root/'model/PRIMARY_LOCK.json').read_text());require(primary['engineering_gate_passed'] and not primary['test_outcomes_read'],'No training gate or test-based primary')
    baseline='Qwen/Qwen3-0.6B::Fixed_512_batch_8';summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour'])
    result=dict(status='passed',raw_files_rewritten=False,fixture_only=False,source_integrity=source,training=training,long_training_labels=long_labels,calibration=cal,timing=timing,test=test,
        configuration_definitions=configurations(),previous_controller_label='Previous Dense Stop',price=price,summary=summary,
        primary_configuration=primary['primary_configuration'],primary_baseline=baseline,
        secondary_baselines=['Qwen/Qwen3-0.6B::ConfidenceStop80_batch_8','Qwen/Qwen3-0.6B::MeanGain_price_0.1_batch_8'],
        checkpoint_pairing=checkpoint_pairing(batches,primary['primary_configuration'],baseline),choice_seal_commit=seal,
        raw_file_sha256={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file()},source_sha256=digest(__file__),
        full_encoder_rerun_locally=False,scope='Official grading, full token/clock ledgers, cached-adapter transitions and frozen serving choices reproduce. Full GPU encoder/optimizer are not rerun locally.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('public','seal-commit','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--arrow-python');p.add_argument('--arrow-pythonpath');a=p.parse_args();r=audit(a.public,a.seal_commit,a.arrow_python,a.arrow_pythonpath)
    Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status=r['status'],test=r['test'])))
