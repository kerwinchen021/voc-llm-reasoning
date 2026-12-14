"""Independent cached-data, retraining, tail calibration and full physical ledger audit."""
from __future__ import annotations
import argparse,hashlib,json,math,random,subprocess
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import require,digest
from scripts.audit_gain_study import check_grades,max_numeric_difference
from scripts.audit_joint_v2 import source_check,ledger,checkpoint_pairing
from scripts.audit_batch_study import trace_check
from scripts.audit_lora_study import model_record
from scripts.audit_tail_stage import audit_training as audit_previous_training
from scripts.import_restart_risk import seal_paths
from scripts.restart_risk_design import ART,REGISTRY,PREVIOUS,OLD,configurations
from scripts.restart_risk_policy import train_resources,cross_calibrate
from scripts.train_restart_risk import cached,utility_loss,select_primary
from scripts.train_tail_stage import partitions
from scripts.lora_value_math import predict
from scripts.measure_restart_risk import select
from scripts.semantic_features import prefix_hash
from scripts.global_gpu_profiles import verify
from scripts.verify_resource_prices import utc
from scripts.cost_latency_metrics import summarize_batches
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def audit_training(root,official,commit):
    reg=json.loads(REGISTRY.read_text())
    for path,sha in reg['training_input_sha256'].items():require(digest(path)==sha,'Cached input changed')
    previous_commit=(PREVIOUS/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    _,_,lineage=audit_previous_training(PREVIOUS/'run',official,previous_commit)
    items=cached();raw=json.loads((root/'model/OOF_PREDICTIONS.json').read_text());maximum_p=maximum_t=0.
    for number,fold in enumerate(partitions(512,128)):
        folder=root/'model'/f'outer-{number}';record=model_record(folder,[items[i]['question_key'] for i in fold['fit']],242+number,commit)
        require(record['training_loss']==utility_loss.__doc__.strip(),'Changed training objective')
        hidden=np.load(folder/'held-features.npy',allow_pickle=False)
        require(hidden.shape==(32,1024) and hidden.dtype==np.float32 and np.isfinite(hidden).all(),'Invalid OOF features')
        for i,h in zip(fold['validation'],hidden):
            p=predict(record,items[i]['state'],h);saved=raw[items[i]['state']['problem_id']]
            for a in p:
                maximum_p=max(maximum_p,abs(p[a]['probability']-saved[a]['probability']))
                maximum_t=max(maximum_t,*(abs(p[a][k]-saved[a][k]) for k in ('action_tokens','submitted_tokens')))
    require(maximum_p<=1e-6 and maximum_t<=.001,'OOF neural outputs differ')
    final=model_record(root/'model',[r['question_key'] for r in items],242,commit)
    require((root/'model/controller.json').read_bytes()==(root/'model/final/controller.json').read_bytes() and digest(root/'model/adapter_and_head.safetensors')==digest(root/'model/final/adapter_and_head.safetensors'),'Deployment model differs')
    trainer_sha=hashlib.sha256(subprocess.check_output(['git','show',commit+':scripts/train_restart_risk.py'])).hexdigest()
    report=json.loads((root/'model/TRAINING_REPORT.json').read_text())
    require(report['source_sha256']==final['restart_trainer_source_sha256']==trainer_sha and report['loss']==utility_loss.__doc__ and report['epochs']==4 and report['prices']==reg['prices'] and report['input_sha256']==reg['training_input_sha256'] and not report['fresh_outcomes_used'] and not report['solver_modified'],'Training provenance differs')
    physical=json.loads((root/'model/resource-model.json').read_text());batches=read_jsonl(PREVIOUS/'run/training/resource-batches.jsonl')
    rebuilt=train_resources(batches,raw);calibrated,calibration=cross_calibrate(items[512:],raw)
    rebuilt['value_model_sha256']=digest(root/'model/controller.json');rebuilt['probability_calibration']=calibration
    difference=max_numeric_difference(rebuilt,physical)
    difference=max(difference,max_numeric_difference(calibrated,json.loads((root/'model/CALIBRATED_OOF_PREDICTIONS.json').read_text())))
    primary=json.loads((root/'model/PRIMARY_LOCK.json').read_text());reselected=select_primary(items,calibrated,physical,batches)
    difference=max(difference,max_numeric_difference(primary,reselected));require(difference<=1e-7,'Calibration/primary selection does not reproduce')
    require(primary['primary_price']>0 and primary['selection_used_fresh_outcomes'] is False,'Accuracy-only or test-selected primary')
    return dict(new=final,cost=physical,primary=primary),dict(fitting_questions=640,cached_training_grades_reproduced=lineage['grades_reproduced'],trainable_parameters=final['trainable_parameters'],outer_folds=4,epochs=4,maximum_oof_probability_error=maximum_p,maximum_oof_token_error=maximum_t,maximum_calibration_selection_error=difference,solver_modified=False)


def audit_measurement(root,name,models,official):
    reg=json.loads(REGISTRY.read_text());folder=root/name;m=json.loads((folder/'manifest.json').read_text());source_check(root,m,'measure_restart_risk.py')
    n=8 if name=='timing8' else 64;bank='timing8.jsonl' if n==8 else 'test64.jsonl'
    require(m['status']=='complete' and m['purpose']=='restart_risk_evaluation' and m['role']==('timing' if n==8 else 'test') and m['source_registry_sha256']==digest(REGISTRY),'Changed complete evaluation role')
    require(m['dataset']['sha256']==reg['cohort_sha256'][bank],'Question bank changed')
    require(models['new']['solver_model']==m['model'] and m['old_model_sha256']==digest(OLD/'controller.json')
        and m['model_sha256']=={key:digest(root/'model'/file) for key,file in
            (('new','controller.json'),('cost','resource-model.json'),('primary','PRIMARY_LOCK.json'))},'Solver/model manifest differs')
    ids=[r['id'] for r in read_jsonl(REGISTRY.parent/bank)];random.Random(42).shuffle(ids)
    require(m['dataset']['ids']==m['evaluated_question_ids']==ids and len(ids)==n,'Question membership/order changed')
    cells=sorted(configurations(),key=lambda c:c['configuration_id']);require(m['configurations']==cells,'Changed comparison grid')
    all_batches=[];queries=[];delay=delta=0.
    for cell in cells:
        d=folder/cell['name'];choices=read_jsonl(d/'states.jsonl');batches=read_jsonl(d/'batches.jsonl');mapping={(r['batch_id'],r['state_id']):r for r in choices}
        uses=cell['family']!='fixed';vectors=np.load(d/'features.npy',allow_pickle=False) if uses else None;seen=[]
        require(len(mapping)==len(choices)==n and len(batches)==n//8,'Lost choices/batches')
        if uses:require(vectors.shape==(n,1024) and vectors.dtype==np.float32 and np.isfinite(vectors).all(),'Invalid exact causal vectors')
        for block,b in enumerate(batches):
            bid=f'block{block}:{cell["name"]}:0';qs=b['queries'];states=[State.from_dict(q['state']) for q in qs];f=b['feature_stage']
            require(b['batch_id']==bid and b['configuration']==cell and b['configuration_id']==cell['configuration_id'] and b['status']=='complete' and not b['fixture_only'] and b['gpu_count']==1 and b['actual_batch_size']==b['requested_batch_size']==8 and b['block_index']==block and b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines'],'Changed physical batch')
            require([s.problem_id for s in states]==ids[8*block:8*(block+1)],'Different common questions')
            if n==64:require(not {' '.join(s.question.split()) for s in states}&set(models['new']['training_questions']),'Training overlap')
            require(f['gpu_forward_calls']==int(uses) and f['wall_seconds']>=0,'Missing feature overhead')
            if uses:
                indexes=[q['decision']['feature_index'] for q in qs];seen.extend(indexes);embeddings=vectors[indexes]
                require(f['gpu_sequences']==8 and f['prefix_sha256']==[prefix_hash(s) for s in states],'Feature prefixes changed')
            else:
                require(f['wall_seconds']==0,'Unregistered fixed feature work');embeddings=np.zeros((8,1024),np.float32)
            aa,bb,values,resource,meta=select(cell,states,embeddings,models,b['prefix_stage_wall_seconds'],f['wall_seconds']);expected=[]
            for i,q in enumerate(qs):
                saved=mapping.pop((bid,q['state_id']));decision=q['decision']
                require(saved['state']==q['state'] and saved['decision']==decision and decision['action_id']==aa[i] and decision['budget']==bb[i],'Sealed intervention differs')
                for want,got in ((None if values is None else values[i],decision['predictions']),(resource,decision['predicted_resources']),(meta,decision['joint_metadata'])):delta=max(delta,max_numeric_difference(want,got))
                if uses:require(decision['feature_vector_sha256']==hashlib.sha256(embeddings[i].tobytes()).hexdigest(),'Feature vector changed')
                expected.extend(ledger(q));queries.append(q)
            delay=max(delay,trace_check(b,expected));require(delta<=1e-7,'Saved decision does not reproduce')
            require(abs((utc(b['completed_at_utc'])-utc(b['admitted_at_utc'])).total_seconds()-b['wall_seconds'])<.1 and b['wall_seconds']+1e-6>=max(q['latency_seconds'] for q in qs),'Allocated timing differs')
            require(min(q['latency_seconds'] for q in qs)+1e-6>=b['prefix_stage_wall_seconds']+f['wall_seconds']+b['controller_stage_wall_seconds'],'Paid shared time omitted')
            all_batches.append(b)
        require(not mapping and (not uses or sorted(seen)==list(range(n))),'Unmatched state/features')
    require(m['counts']==dict(queries=n*16,batches=n//8*16,errors=0),'Incomplete evaluation counts')
    shuffled=configurations();random.Random(42).shuffle(shuffled);expected=[]
    for block in range(n//8):
        rot=7*block%16;expected.extend(f'block{block}:{c["name"]}:0' for c in shuffled[rot:]+shuffled[:rot])
    require([b['batch_id'] for b in sorted(all_batches,key=lambda b:utc(b['admitted_at_utc']))]==expected,'Counterbalanced order changed')
    grades=check_grades([dict(state=q['state']) for q in queries],[q['action_record'] for q in queries],official,'numeric_v2')
    return all_batches,dict(questions=n,configurations=16,queries=len(queries),grades_reproduced=grades,maximum_prediction_difference=delta,maximum_trace_resolution_delay=delay,role='training_timing' if n==8 else 'fresh64_confirmation')


def audit(root,seal,official_path):
    import pyarrow.parquet as pq
    root=Path(root);public=root.parent;reg=json.loads(REGISTRY.read_text());commit=(public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(digest(official_path)==reg['official_train_parquet_sha256'],'Changed official gold source');official={'train':pq.read_table(official_path).to_pylist()}
    proof=json.loads((public/'IMPORT_FULL.json').read_text());require(proof['choice_seal_commit']==seal,'Unsealed fresh outcomes')
    for path,sha in proof['imported_raw_sha256'].items():require(digest(root/path)==sha,'Raw imported outcome changed')
    for p in seal_paths(public):require(hashlib.sha256(subprocess.check_output(['git','show',seal+':'+p.as_posix()])).hexdigest()==digest(p),'Choice/model seal changed')
    models,training=audit_training(root,official,commit);models['old']=json.loads((OLD/'controller.json').read_text());models['old']['gpu_usd_per_hour']=models['new']['gpu_usd_per_hour']
    price=json.loads((public/'ACTIVE_PRICE.json').read_text());snap=json.loads((public/'PRICE_SNAPSHOT.json').read_text());require(verify(snap,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,'Unverified regional prices')
    require(models['new']['gpu_usd_per_hour']==price['gpu_usd_per_hour'],'Wrong model deployment price')
    allocation=json.loads((public/'FINAL_ALLOCATION.json').read_text());execution=json.loads((root/'study-plan.json').read_text());seconds=math.ceil((utc(allocation['provider_stop_utc'])-utc(allocation['provider_start_utc'])).total_seconds())
    require(0<=execution['provider_start_epoch']-utc(snap['retrieved_at_utc']).timestamp()<=7200,'Stale allocation price snapshot')
    total=allocation['prior_closed_planning_usd']+.6+allocation['failed_request_reserve_usd']+seconds*allocation['hourly_guard_usd']/3600
    require(allocation['status']=='closed_gpu_stopped_archive_verified' and seconds==allocation['rounded_allocated_seconds'] and abs(total-allocation['closed_cumulative_conservative_planning_usd'])<1e-9 and total-allocation['prior_closed_planning_usd']<=4+1e-6 and total<=execution['project_total_limit_usd'] and execution['new_stage_allowance_usd']==4 and not execution['allowance_reset'] and not execution['further_stage_authorized'],'Closed expense chain differs')
    require(allocation['source_commit']==commit==execution['source_commit'] and allocation['archive_sha256']==proof['archive_sha256'] and execution['provider_deadline_epoch']-execution['provider_start_epoch']<=10680 and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Source/archive/deadline mismatch')
    done=json.loads((root/'completed.json').read_text());freeze=json.loads((root/'MODEL_FREEZE.json').read_text())
    require((root/'exit_code.txt').read_text().strip()=='0' and done['status']=='complete' and done['fresh_questions']==64 and not done['further_stage_started'] and not freeze['fresh_generation_started'] and freeze['sha256']==done['model_sha256'] and all(digest(root/'model'/p)==sha for p,sha in freeze['sha256'].items()),'Incomplete or changed frozen model')
    _,timing=audit_measurement(root,'timing8',models,official);batches,test=audit_measurement(root,'test64',models,official)
    lock=json.loads((root/'EVALUATION_LOCK.json').read_text());wall=json.loads((root/'timing8/manifest.json').read_text())['wall_s']
    require(lock['questions']==64 and abs(lock['estimated_seconds']-(1.25*wall*8+300))<1e-8 and lock['estimated_seconds']<=lock['remaining_seconds']-300,'Runtime gate used non-time evidence')
    require(utc(freeze['frozen_at_utc'])<utc(json.loads((root/'timing8/manifest.json').read_text())['started_at_utc']) and utc(done['finished_at_utc']).timestamp()<=execution['guest_deadline_epoch'],'Post-measurement fitting or deadline overrun')
    primary=models['primary']['primary_configuration']
    return dict(status='passed',fixture_only=False,raw_files_rewritten=False,source_sha256=digest(__file__),source_commit=commit,training=training,timing=timing,test=test,price=price,summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour']),primary_configuration=primary,primary_baseline=reg['baseline'],secondary_baselines=['Qwen/Qwen3-0.6B::PriorLoRA_budgeted_1_batch_8'],checkpoint_pairing=checkpoint_pairing(batches,primary,reg['baseline']),choice_seal_commit=seal,closed_allocation_sha256=digest(public/'FINAL_ALLOCATION.json'),scope='Single-backbone64-question fresh train-split-held-out evaluation, eight common blocks and one serving repeat; no prior-paper or universal superiority claim.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','choice-seal','official','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=audit(a.root,a.choice_seal,a.official);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':r['status'],'test':r['test'],'training':r['training']}))
