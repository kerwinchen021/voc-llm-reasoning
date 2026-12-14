"""Independent reproduction of paired fitting labels, portable heads and service."""
from __future__ import annotations
import argparse, hashlib, json, math, random, subprocess
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.audit_joint_v2 import source_check, ledger, checkpoint_pairing
from scripts.audit_batch_study import trace_check
from scripts.advantage_design import ART, REGISTRY, BASE_REGISTRY, ENCODER, PREVIOUS, PRICES, configurations, evaluation_size
from scripts.advantage_head import budget_accuracy
from scripts.advantage_models import KINDS, fit, predict
from scripts.advantage_policy import plan
from scripts.collect_advantage import contexts, collection_size
from scripts.collect_joint_v2 import requested_actions
from scripts.joint_actions_v2 import available, REFERENCE
from scripts.restart_risk_policy import train_resources
from scripts.train_advantage_voc import prior_values
from scripts.train_restart_risk import cached
from scripts.measure_advantage_voc import select
from scripts.semantic_features import prefix_hash
from scripts.audit_tree_roundoff import check_predictions as check_tree_predictions
from scripts.import_advantage_archive import seal_paths
from scripts.global_gpu_profiles import verify
from scripts.cost_latency_metrics import summarize_batches
from scripts.verify_resource_prices import utc
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def phase_source(root,phase):
    proof=json.loads((root/'SOURCE_AMENDMENT.json').read_text())
    if phase=='collection':return proof['orchestration_source_commit']
    later=root/'SOURCE_AMENDMENT_2.json'
    return json.loads(later.read_text())['phase_source_commit'] if later.exists() else proof['phase_source_commit']


def training(root, official):
    directory=root/'training';m=json.loads((directory/'manifest.json').read_text());source_check(root,m,'collect_advantage.py',phase_source(root,'collection'))
    reg=json.loads(REGISTRY.read_text());new=json.loads((directory/'new-training-items.json').read_text());n=len(new)
    require(m['status']=='complete' and m['purpose']=='advantage_fitting' and n==m['new_training_questions']
        and n in (128,192,256) and m['dataset']['sha256']==reg['cohort_sha256']['train256.jsonl']
        and m['source_registry_sha256']==digest(BASE_REGISTRY), 'Changed fitting cohort')
    ids=[r['id'] for r in read_jsonl(REGISTRY.parent/'train256.jsonl')];random.Random(42).shuffle(ids)
    require(m['dataset']['ids']==ids and m['collected_question_ids']==ids[:n]
        and [r['state']['problem_id'] for r in new]==ids[:n], 'Changed fitting IDs/order')
    hidden=np.load(directory/'features.npy',allow_pickle=False)
    require(hidden.shape==(n,1024) and hidden.dtype==np.float32 and np.isfinite(hidden).all(), 'Invalid frozen features')
    old=cached();require(len(old)==640 and len({r['question_key'] for r in old+new})==640+n, 'Training overlap')
    batches=read_jsonl(directory/'resource-batches.jsonl');require(len(batches)==n//8*12, 'Lost fitting contexts')
    queries=[];delay=0.;by_id={r['state']['problem_id']:r for r in new}
    for block in range(n//8):
        rows=batches[12*block:12*(block+1)]
        require([(b['kind'],b['target_action_id'],b['repeat']) for b in rows]==contexts(block), 'Changed fitting schedule')
        observed={pid:{} for pid in ids[8*block:8*(block+1)]}
        for b in rows:
            require(b['block_index']==block and b['action_wall_seconds']>0, 'Changed fitting clock')
            f=b['feature_stage'];states=[State.from_dict(q['state']) for q in b['queries']]
            require([s.problem_id for s in states]==ids[8*block:8*(block+1)] and f['gpu_forward_calls']==1
                and f['gpu_sequences']==8 and f['prefix_sha256']==[prefix_hash(s) for s in states], 'Fitting feature identity drift')
            requested=requested_actions(b['kind'],b['target_action_id'],b['repeat'],block);expected=[]
            for s,q,wanted in zip(states,b['queries'],requested):
                require(q['state']==by_id[s.problem_id]['state'] and q['decision']['requested_action_id']==wanted, 'Forked fitting prefix changed')
                a=wanted if wanted in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP'
                require(q['decision']['action_id']==a, 'Fitting action eligibility changed')
                expected.extend(ledger(q,repeat=b['repeat'],deployment=False));queries.append(q)
                if b['kind']=='uniform' and b['target_action_id'] in by_id[s.problem_id]['observed']:
                    observed[s.problem_id].setdefault(b['target_action_id'],[]).append(q['action_record'])
            delay=max(delay,trace_check(b,expected))
        for pid,actions in observed.items():
            require(set(actions)==set(by_id[pid]['observed']), 'Missing actual action labels')
            for a,rr in actions.items():
                require(len(rr)==2, 'Changed paired repeat count')
                target=[np.mean([r['correct'] for r in rr]),np.mean([r['cost']['generated_tokens'] for r in rr])/1024,
                    np.mean([r['cost']['input_tokens_submitted'] for r in rr])/1024]
                require(np.max(abs(np.array(target)-by_id[pid]['observed'][a]))<1e-12,'MC labels differ from measured rollouts')
    require(m['counts']==dict(queries=n//8*12*8,batches=n//8*12,errors=0),'Fitting count mismatch')
    lock=json.loads((directory/'TRAIN_SIZE_LOCK.json').read_text())
    require(collection_size(lock['first_block_seconds'],lock['remaining_seconds'])==n==lock['questions'],'Training size was not time-only')
    grades=check_grades([{'state':q['state']} for q in queries],[q['action_record'] for q in queries],official,'numeric_v2')
    return old,new,batches,dict(questions=n,grades_reproduced=grades,maximum_trace_resolution_delay=delay,old_fitting_questions=640)


def heads(root, old, new, batches):
    reg=json.loads(REGISTRY.read_text());folder=root/'model';report=json.loads((folder/'PRIMARY_LOCK.json').read_text())
    for path,sha in reg['fitting_input_sha256'].items():require(digest(path)==sha,'Frozen fitting source changed')
    commit=phase_source(root,'fitting')
    require(report['phase_source_commit']==commit and report['model_kinds']==list(KINDS),'Unexpected amended head bank')
    for name,field in [('train_advantage_voc.py','source_sha256'),('advantage_head.py','head_source_sha256')]:
        require(hashlib.sha256(subprocess.check_output(['git','show',commit+':scripts/'+name])).hexdigest()==report[field],'Executed trainer/head differs')
    for name,sha in report['supporting_source_sha256'].items():
        require(hashlib.sha256(subprocess.check_output(['git','show',commit+':scripts/'+name])).hexdigest()==sha,'Amended model helper differs')
    require(not report['fresh_outcomes_used'] and not report['solver_modified'] and not report['upstream_encoder_modified']
        and report['old_fitting_questions']==640 and report['new_training_questions']==len(new)
        and report['upstream_encoder_sha256']==digest(ENCODER/'controller.json')
        and report['upstream_weights_sha256']==digest(ENCODER/'adapter_and_head.safetensors'), 'Changed fitting provenance')
    for path,sha in report['input_sha256'].items():
        # Saved paths are relative to the original remote workspace.
        local=root/Path(path).relative_to('outputs/advantage-voc')
        require(digest(local)==sha,'Fitting input bytes changed')
    h=np.r_[np.load(folder/'old-features.npy',allow_pickle=False),np.load(root/'training/features.npy',allow_pickle=False)]
    items=old+new;n=len(new);priors=prior_values(items,h)
    stored_priors=json.loads((folder/'PRIOR_VALUES.json').read_text())
    delta=max_numeric_difference(priors,stored_priors);require(delta<1e-7,'Frozen neural priors differ')
    # Refit from the actual persisted fitter inputs after independently checking
    # the neural math, rather than propagating platform roundoff through trees.
    priors=stored_priors
    old_batches=read_jsonl('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl')
    offset=1+max(b['block_index'] for b in old_batches);combined=old_batches+[{**b,'block_index':offset+b['block_index']} for b in batches]
    summaries=[];tree_replay=[]
    for kind in KINDS:
        path=folder/kind;folds=json.loads((path/'FOLDS.json').read_text());predictions={}
        cached_predictions=json.loads((path/'OOF_PREDICTIONS.json').read_text())
        for f in range(4):
            held=[640+i for i in range(n) if (i//8)%4==f];ids=list(range(640))+[640+i for i in range(n) if (i//8)%4!=f]
            require(folds[f]==dict(fitting_question_ids=[items[i]['state']['problem_id'] for i in ids],held_question_ids=[items[i]['state']['problem_id'] for i in held]), 'OOF membership differs')
            rebuilt=fit([items[i] for i in ids],[priors[i] for i in ids],kind,hidden=h[ids]);saved=json.loads((path/f'fold-{f}.json').read_text())
            delta=max(delta,max_numeric_difference(rebuilt,saved));require(delta<1e-7,'Fold head weights differ')
            vv=predict(saved,[items[i]['state'] for i in held],[priors[i] for i in held],hidden=h[held])
            if 'boost' in kind:
                recorded=[cached_predictions[items[i]['state']['problem_id']] for i in held]
                tree_replay.append(dict(fold=f,**check_tree_predictions(saved,[items[i]['state'] for i in held],
                    [priors[i] for i in held],h[held],recorded)))
                vv=recorded
            predictions.update({items[i]['state']['problem_id']:v for i,v in zip(held,vv)})
        final=fit(items,priors,kind,hidden=h);delta=max(delta,max_numeric_difference(final,json.loads((path/'head.json').read_text())))
        old_predictions=predict(final,[r['state'] for r in old],priors[:640],hidden=h[:640])
        if 'boost' in kind:
            recorded=[cached_predictions[r['state']['problem_id']] for r in old]
            tree_replay.append(dict(fold='final-old-fit',**check_tree_predictions(json.loads((path/'head.json').read_text()),
                [r['state'] for r in old],priors[:640],h[:640],recorded)))
            old_predictions=recorded
        predictions.update({r['state']['problem_id']:v for r,v in zip(old,old_predictions)})
        delta=max(delta,max_numeric_difference(predictions,cached_predictions))
        # These validated serialized values were the executed calibration inputs.
        predictions=cached_predictions
        cost=train_resources(combined,predictions);delta=max(delta,max_numeric_difference(cost,json.loads((path/'resource-model.json').read_text())))
        require(delta<1e-7,'Final head/OOF/resource calibration failed reproduction')
        cost=json.loads((path/'resource-model.json').read_text())
        rows=[]
        for price in PRICES:
            grades=[];tokens=[];resources=[];actions=[]
            for b in range(n//8):
                group=new[8*b:8*(b+1)];states=[State.from_dict(r['state']) for r in group];evidence=batches[12*b]
                aa,rr,_=plan([predictions[s.problem_id] for s in states],states,cost,price,
                    prefix_seconds=evidence['prefix_wall_seconds'],feature_seconds=evidence['feature_stage']['wall_seconds'])
                actions+=aa;resources.append([rr['batch_seconds'],rr['mean_latency_seconds']])
                grades.extend(r['observed'][a][0] for r,a in zip(group,aa))
                tokens.extend(len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(group,aa))
            rows.append(dict(kind=kind,price=price,mc_accuracy=float(np.mean(grades)),mc_full_generated_tokens=float(np.mean(tokens)),
                predicted_wall_seconds=float(np.mean(resources,0)[0]),predicted_mean_latency_seconds=float(np.mean(resources,0)[1]),actions=actions))
        scores=[budget_accuracy([r['mc_full_generated_tokens'] for r in rows],[r['mc_accuracy'] for r in rows],report['new_reference_mc_full_tokens']*q) for q in (.6,.8,1.,1.2)]
        scores=[v if np.isfinite(v) else None for v in scores]
        summaries.append(dict(kind=kind,new_question_oof_token_frontier_score=float(np.mean([v if v is not None else 0. for v in scores])),cap_accuracies=scores,operating_points=rows))
    delta=max(delta,max_numeric_difference(summaries,report['all_models']));require(delta<1e-7,'Training policy replay differs')
    chosen=max(summaries,key=lambda r:(r['new_question_oof_token_frontier_score'],-KINDS.index(r['kind'])))
    reference=float(np.mean([r['observed'].get('CONTINUE512',r['observed']['STOP'])[0] for r in new]))
    candidates=[r for r in chosen['operating_points'] if r['price']>0];eligible=[r for r in candidates if r['mc_accuracy']>=reference-1e-12]
    primary=min(eligible or candidates,key=lambda r:(0 if eligible else -r['mc_accuracy'],r['predicted_wall_seconds']+r['predicted_mean_latency_seconds'],r['price']))
    require(report['primary_kind']==chosen['kind'] and report['primary_price']==primary['price'] and primary['price']>0,'Training-only primary selection differs')
    for name in ('head.json','resource-model.json'):
        require((folder/name).read_bytes()==(folder/chosen['kind']/name).read_bytes()
            or max_numeric_difference(json.loads((folder/name).read_text()),json.loads((folder/chosen['kind']/name).read_text()))<1e-12,'Deployment is not the selected model')
    return {k:json.loads(p.read_text()) for k,p in dict(head=folder/'head.json',cost=folder/'resource-model.json',primary=folder/'PRIMARY_LOCK.json',
        previous=ENCODER/'controller.json',previous_cost=ENCODER/'resource-model.json').items()},dict(new_questions=n,old_questions=640,folds=4,
        maximum_prediction_weight_calibration_difference=delta,primary_kind=chosen['kind'],primary_price=primary['price'],new_question_oof=True,whole_pipeline_nested=False,
        boosted_tree_numerical_boundary_replay=tree_replay,tree_roundoff_audit_source_sha256=digest('scripts/audit_tree_roundoff.py'))


def measurement(root,name,models,official,training_keys,*,registry_path=None,source_commit=None):
    registry=Path(registry_path or REGISTRY)
    folder=root/name;m=json.loads((folder/'manifest.json').read_text());source_check(root,m,'measure_advantage_voc.py',source_commit or phase_source(root,'evaluation'));reg=json.loads(registry.read_text())
    n=len(m['dataset']['ids']);bank='timing8.jsonl' if name=='timing8' else f'test{n}.jsonl'
    require(m['status']=='complete' and m['purpose']=='advantage_evaluation' and m['source_registry_sha256']==digest(registry)
        and m['dataset']['sha256']==reg['cohort_sha256'][bank] and n in ((8,) if name=='timing8' else (64,128,192)),'Changed complete measurement')
    paths=dict(head=root/'model/head.json',cost=root/'model/resource-model.json',primary=root/'model/PRIMARY_LOCK.json',previous=ENCODER/'controller.json',previous_cost=ENCODER/'resource-model.json')
    require(m['model_sha256']=={k:digest(p) for k,p in paths.items()} and m['upstream_weights_sha256']==digest(ENCODER/'adapter_and_head.safetensors'),'Measurement model differs')
    ids=[r['id'] for r in read_jsonl(registry.parent/bank)];random.Random(42).shuffle(ids)
    require(m['dataset']['ids']==m['evaluated_question_ids']==ids,'Changed common question bank/order')
    cells=sorted(configurations(),key=lambda c:c['configuration_id']);require(m['configurations']==cells,'Changed strategy grid');k=len(cells)
    all_batches=[];queries=[];delta=delay=0.
    for cell in cells:
        d=folder/cell['name'];choices=read_jsonl(d/'states.jsonl');batches=read_jsonl(d/'batches.jsonl');mapping={(r['batch_id'],r['state_id']):r for r in choices}
        uses=cell['family']!='fixed';vectors=np.load(d/'features.npy',allow_pickle=False) if uses else None;seen=[]
        require(len(mapping)==len(choices)==n and len(batches)==n//8,'Lost choices or batches')
        if uses:require(vectors.shape==(n,1024) and vectors.dtype==np.float32 and np.isfinite(vectors).all(),'Invalid features')
        for block,b in enumerate(batches):
            bid=f'block{block}:{cell["name"]}:0';qs=b['queries'];states=[State.from_dict(q['state']) for q in qs];f=b['feature_stage']
            require(b['batch_id']==bid and b['configuration']==cell and b['configuration_id']==cell['configuration_id'] and b['status']=='complete'
                and not b['fixture_only'] and b['gpu_count']==1 and b['actual_batch_size']==b['requested_batch_size']==8
                and b['block_index']==block and b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines'],'Changed physical service batch')
            require([s.problem_id for s in states]==ids[8*block:8*(block+1)],'Changed common block')
            if name=='test': require(not {' '.join(s.question.split()) for s in states}&training_keys,'Train/test overlap')
            require(f['gpu_forward_calls']==int(uses) and f['wall_seconds']>=0,'Missing feature charge')
            if uses:
                indexes=[q['decision']['feature_index'] for q in qs];seen+=indexes;embeddings=vectors[indexes]
                require(f['gpu_sequences']==8 and f['prefix_sha256']==[prefix_hash(s) for s in states],'Feature prefix differs')
            else:
                embeddings=np.zeros((8,1024),np.float32);require(f['wall_seconds']==0,'Fixed policy got unregistered features')
            aa,bb,values,resource,meta=select(cell,states,embeddings,models,b['prefix_stage_wall_seconds'],f['wall_seconds']);expected=[]
            for i,q in enumerate(qs):
                saved=mapping.pop((bid,q['state_id']));decision=q['decision']
                require(saved['state']==q['state'] and saved['decision']==decision and decision['action_id']==aa[i] and decision['budget']==bb[i],'Sealed decision differs')
                for want,got in ((None if values is None else values[i],decision['predictions']),(resource,decision['predicted_resources']),(meta,decision['joint_metadata'])):
                    delta=max(delta,max_numeric_difference(want,got))
                if uses:require(decision['feature_vector_sha256']==hashlib.sha256(embeddings[i].tobytes()).hexdigest(),'Feature bytes changed')
                expected+=ledger(q);queries.append(q)
            delay=max(delay,trace_check(b,expected));require(delta<1e-7,'Saved policy predictions do not reproduce')
            require(abs((utc(b['completed_at_utc'])-utc(b['admitted_at_utc'])).total_seconds()-b['wall_seconds'])<.1
                and b['wall_seconds']+1e-6>=max(q['latency_seconds'] for q in qs),'Batch clock differs')
            require(min(q['latency_seconds'] for q in qs)+1e-6>=b['prefix_stage_wall_seconds']+f['wall_seconds']+b['controller_stage_wall_seconds'],'Shared paid work omitted')
            all_batches.append(b)
        require(not mapping and (not uses or sorted(seen)==list(range(n))),'Unmatched features/choices')
    require(m['counts']==dict(queries=n*k,batches=n//8*k,errors=0),'Incomplete service counts')
    shuffled=configurations();random.Random(42).shuffle(shuffled);expected=[]
    for block in range(n//8):
        rot=7*block%k;expected.extend(f'block{block}:{c["name"]}:0' for c in shuffled[rot:]+shuffled[:rot])
    require([b['batch_id'] for b in sorted(all_batches,key=lambda b:utc(b['admitted_at_utc']))]==expected,'Counterbalancing differs')
    grades=check_grades([{'state':q['state']} for q in queries],[q['action_record'] for q in queries],official,'numeric_v2')
    return all_batches,dict(questions=n,configurations=k,queries=len(queries),grades_reproduced=grades,
        maximum_prediction_difference=delta,maximum_trace_resolution_delay=delay,role='training_timing' if name=='timing8' else 'official_test_confirmation')


def audit(root,seal,train_path,test_path):
    import pyarrow.parquet as pq
    root=Path(root);public=root.parent;reg=json.loads(REGISTRY.read_text());commit=(public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    bundle=json.loads((public/'SOURCE_BUNDLE.json').read_text())
    require(bundle['source_commit']==commit, 'Source archive commit changed')
    amendment=json.loads((root/'SOURCE_AMENDMENT.json').read_text());deployed=json.loads((root/'SOURCE_DEPLOYED.json').read_text())
    require((root/'SOURCE_AMENDMENT.json').read_bytes()==(public/'SOURCE_AMENDMENT.json').read_bytes()
        and amendment['orchestration_source_commit']==commit and amendment['base_registry_sha256']==digest(BASE_REGISTRY)
        and deployed['phase_source_commit']==amendment['phase_source_commit']
        and deployed['before_head_fitting'] and deployed['before_test_generation'],'Missing prospective amendment proof')
    later=json.loads((root/'SOURCE_AMENDMENT_2.json').read_text());deployed2=json.loads((root/'SOURCE_DEPLOYED_2.json').read_text())
    previous_registry=REGISTRY.with_name('manifest-v2.json')
    require((root/'SOURCE_AMENDMENT_2.json').read_bytes()==(public/'SOURCE_AMENDMENT_2.json').read_bytes()
        and amendment['new_registry_sha256']==digest(previous_registry)
        and later['previous_registry_sha256']==digest(previous_registry) and later['new_registry_sha256']==digest(REGISTRY)
        and later['previous_phase_source_commit']==amendment['phase_source_commit']
        and deployed2['phase_source_commit']==later['phase_source_commit'] and deployed2['before_registered_head_fitting']
        and deployed2['before_test_generation'],'Missing second prospective amendment chain')
    require(json.loads(BASE_REGISTRY.read_text())['cohort_sha256']==reg['cohort_sha256']
        and json.loads(BASE_REGISTRY.read_text())['config_sha256']==reg['config_sha256'],'Amendment changed questions or solver settings')
    effective={**bundle['file_sha256'],**amendment['remote_files_sha256'],**later['remote_files_sha256']}
    for record in (amendment,later):
        for name,sha in record['remote_files_sha256'].items():
            require(hashlib.sha256(subprocess.check_output(['git','show',record['phase_source_commit']+':'+name])).hexdigest()==sha,'Amended source was not in its declared Git commit')
    helpers=('advantage_head.py','advantage_policy.py','advantage_design.py','train_advantage_voc.py',
        'collect_advantage.py','measure_advantage_voc.py','lora_value_math.py','lora_value_controller.py',
        'measure_tail_stage.py','restart_risk_policy.py','batch_tail_cost.py','batch_tail_allocator.py',
        'collect_joint_v2.py','measure_lora_study.py','measure_batch_voc.py','continuous_backend.py','advantage_models.py','semantic_advantage_head.py')
    for name in helpers:
        require(digest('scripts/'+name)==effective['scripts/'+name], 'Replay helper differs from executed source')
    old_physical='artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl'
    require(digest(old_physical)==bundle['file_sha256'][old_physical], 'Cached physical fitting input changed')
    require(digest(train_path)==reg['source_parquet_sha256']['train'] and digest(test_path)==reg['source_parquet_sha256']['test'],'Official gold snapshot changed')
    official={'train':pq.read_table(train_path).to_pylist(),'test':pq.read_table(test_path).to_pylist()}
    proof=json.loads((public/'IMPORT_FULL.json').read_text());require(proof['choice_seal_commit']==seal,'Unsealed full outcomes')
    for name,sha in proof['imported_raw_sha256'].items():require(digest(root/name)==sha,'Imported raw bytes changed')
    for p in seal_paths(public):require(hashlib.sha256(subprocess.check_output(['git','show',seal+':'+p.as_posix()])).hexdigest()==digest(p),'Sealed model/choice bytes changed')
    old,new,batches,collection=training(root,official);models,fitting=heads(root,old,new,batches)
    require(utc(deployed['verified_at_utc'])<utc(deployed2['verified_at_utc'])<utc(models['primary']['started_at_utc']),'Source amended after registered head fitting')
    training_keys={r['question_key'] for r in old+new};_,timing=measurement(root,'timing8',models,official,training_keys)
    batches,test=measurement(root,'test',models,official,training_keys)
    price=json.loads((public/'ACTIVE_PRICE.json').read_text());snap=json.loads((public/'PRICE_SNAPSHOT.json').read_text())
    require(verify(snap,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,'Regional price failed reproduction')
    allocation=json.loads((public/'FINAL_ALLOCATION.json').read_text());execution=json.loads((root/'study-plan.json').read_text())
    seconds=math.ceil((utc(allocation['provider_stop_utc'])-utc(allocation['provider_start_utc'])).total_seconds())
    total=allocation['prior_closed_planning_usd']+.8+allocation['failed_request_reserve_usd']+seconds*allocation['hourly_guard_usd']/3600
    require(allocation['status']=='closed_gpu_stopped_archive_verified' and seconds==allocation['rounded_allocated_seconds']
        and abs(total-allocation['closed_cumulative_conservative_planning_usd'])<1e-9 and total<=70.
        and execution['project_total_limit_usd']==70. and not execution['allowance_reset'],'Closed cumulative budget differs')
    require(allocation['source_commit']==commit==execution['source_commit'] and allocation['archive_sha256']==proof['archive_sha256']
        and 0<=execution['provider_start_epoch']-utc(snap['retrieved_at_utc']).timestamp()<=7200
        and execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600,'Source/archive/deadline differs')
    done=json.loads((root/'completed.json').read_text());freeze=json.loads((root/'MODEL_FREEZE.json').read_text());lock=json.loads((root/'EVALUATION_LOCK.json').read_text())
    require((root/'exit_code.txt').read_text().strip()=='0' and done['status']=='complete' and done['fresh_questions']==test['questions']
        and not done['further_stage_started'] and not freeze['fresh_generation_started'] and freeze['sha256']==done['model_sha256']
        and all(digest(root/'model'/p)==sha for p,sha in freeze['sha256'].items()),'Incomplete or changed frozen head')
    require(evaluation_size(lock['timing_seconds'],lock['remaining_seconds'])==lock['questions']==test['questions']
        and abs(lock['timing_seconds']-json.loads((root/'timing8/manifest.json').read_text())['wall_s'])<1e-8,'Test size was not timing-only')
    require(utc(freeze['frozen_at_utc'])<utc(json.loads((root/'timing8/manifest.json').read_text())['started_at_utc'])
        and utc(done['finished_at_utc']).timestamp()<=execution['guest_deadline_epoch'],'Model fitted after evaluation or deadline exceeded')
    primary=models['primary']['primary_configuration'];baseline=reg['baseline']
    return dict(status='passed',fixture_only=False,raw_files_rewritten=False,source_sha256=digest(__file__),source_commit=commit,
        collection=collection,training=fitting,timing=timing,test=test,price=price,
        summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour']),primary_configuration=primary,primary_baseline=baseline,
        secondary_baselines=['Qwen/Qwen3-0.6B::ConfidenceStop80_batch_8','Qwen/Qwen3-0.6B::MatchedConfidenceStop80_batch_8','Qwen/Qwen3-0.6B::PreviousRisk02_batch_8'],
        phase_source_commits=dict(collection=commit,fitting=later['phase_source_commit'],evaluation=later['phase_source_commit']),
        checkpoint_pairing=checkpoint_pairing(batches,primary,baseline),choice_seal_commit=seal,closed_allocation_sha256=digest(public/'FINAL_ALLOCATION.json'),
        scope='One frozen backbone, unused official test cohort, common eight-question blocks. No old cohort pooling, oracle selection, or paper-baseline claim.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','choice-seal','train','test','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=audit(a.root,a.choice_seal,a.train,a.test);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':r['status'],'test':r['test'],'training':r['training']}))
