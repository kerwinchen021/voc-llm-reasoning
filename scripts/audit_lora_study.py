"""Independent labels, paid resources and numerical causal decisions for LoRA confirmation."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import numpy as np
from scripts.audit_joint_v2 import source_check,ledger,checkpoint_pairing
from scripts.audit_batch_study import trace_check
from scripts.audit_budget_trial import require_committed_files
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import check_grades,max_numeric_difference
from scripts.cost_latency_metrics import summarize_batches
from scripts.import_lora_archive import seal_paths
from scripts.lora_study_design import REGISTRY,PRIMARY,BASELINE,configurations,test_size
from scripts.measure_lora_study import V2,select
from scripts.lora_value_math import predict as predict_head
from scripts.semantic_features import prefix_hash
from scripts.train_lora_action_values import design,accuracy_only_diagnostic
from scripts.train_joint_actions_v2 import scores,attach_resources
from scripts.global_gpu_profiles import verify
from scripts.verify_resource_prices import utc
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def audit_evaluation(root,name,models,official,registry,sealed=False):
    directory=root/name;m=json.loads((directory/'manifest.json').read_text());source_check(root,m,'measure_lora_study.py')
    require(m['purpose']=='lora_voc_evaluation' and m['status']=='complete' and m['service_mode']=='continuous' and
        m['accuracy_used_for_runtime_planning'] is False and m['run_config']['purpose']==('evaluation' if sealed else 'development'),'Invalid evaluation role')
    cells=sorted(configurations(),key=lambda c:c['configuration_id']);require(cells==m['configurations'],'Changed grid')
    require(all(v['solver_model']==m['model'] for v in models.values()),'Frozen model/runtime mismatch')
    require(m['model_sha256']=={'joint_v2':digest(V2),'lora':digest(root/'model/controller.json')},'Changed controller artifact')
    bank=next((f for f,sha in registry['cohort_sha256'].items() if sha==m['dataset']['sha256']),None)
    require(bank and (bank.startswith('test') if sealed else bank=='timing8.jsonl'),'Unregistered question bank')
    ids=[r['id'] for r in read_jsonl(REGISTRY.parent/bank)];random.Random(42).shuffle(ids)
    require(ids==m['dataset']['ids'],'Question order changed')
    batches_all=[];items=[];actions=[];difference=0.;delay=0.
    for cell in cells:
        folder=directory/cell['name'];choices=read_jsonl(folder/'states.jsonl');batches=read_jsonl(folder/'batches.jsonl')
        mapping={(r['batch_id'],r['state_id']):r for r in choices};require(len(mapping)==len(choices)==len(ids),'Lost/duplicate choices')
        uses=cell['family']!='fixed'
        vectors=np.load(folder/'features.npy',allow_pickle=False) if uses else np.zeros((len(ids),1024),np.float32)
        require(vectors.shape==(len(ids),1024) and vectors.dtype==np.float32 and np.isfinite(vectors).all(),'Invalid causal features')
        require(len(batches)==len(ids)//8,'Missing batches');seen=[]
        for block,b in enumerate(batches):
            bid=f'block{block}:{cell["name"]}:0';qs=b['queries'];states=[State.from_dict(q['state']) for q in qs]
            require(b['batch_id']==bid and b['block_index']==block and b['configuration']==cell and b['configuration_id']==cell['configuration_id'] and
                b['status']=='complete' and not b['fixture_only'] and b['gpu_count']==1 and b['actual_batch_size']==b['requested_batch_size']==8 and
                b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines'],'Changed physical batch')
            require([s.problem_id for s in states]==ids[8*block:8*(block+1)],'Changed batch membership')
            if sealed:require(not set(models['lora']['training_questions'])&{' '.join(s.question.split()) for s in states},'Train/test overlap')
            f=b['feature_stage'];require(f['gpu_forward_calls']==(8 if uses else 0) and f['wall_seconds']>=0,'Uncharged feature calls')
            if uses:
                require(f['prefix_sha256']==[prefix_hash(s) for s in states],'Feature prefix drift')
                indices=[q['decision']['feature_index'] for q in qs];require(all(type(i) is int and 0<=i<len(vectors) for i in indices),'Invalid feature index')
                seen.extend(indices);embeddings=vectors[indices]
            else:
                require(f['wall_seconds']==0 and all(q['decision']['feature_index'] is None for q in qs),'Unexpected feature stage')
                embeddings=np.zeros((8,1024),np.float32)
            aa,bb,pred,resources,meta=select(cell,states,embeddings,models,b['prefix_stage_wall_seconds'],f['wall_seconds']);expected_requests=[]
            for i,q in enumerate(qs):
                saved=mapping.pop((bid,q['state_id']),None);d=q['decision']
                require(saved and saved['state']==q['state'] and saved['decision']==d and saved['configuration_id']==cell['configuration_id'] and not saved['fixture_only'],'Changed sealed pre-outcome choice')
                require(d['action_id']==aa[i] and d['budget']==bb[i],'Decision did not reproduce')
                for expected,actual in ((None if pred is None else pred[i],d['predictions']),(resources,d['predicted_resources']),(meta,d['joint_metadata'])):
                    difference=max(difference,max_numeric_difference(json.loads(json.dumps(expected)),actual))
                require(difference<=1e-7,'Prediction/resource/constraint reproduction failed')
                if uses:require(d['feature_vector_sha256']==hashlib.sha256(embeddings[i].tobytes()).hexdigest(),'Feature bytes changed')
                expected_requests.extend(ledger(q));items.append({'state':q['state']});actions.append(q['action_record'])
            elapsed=(utc(b['completed_at_utc'])-utc(b['admitted_at_utc'])).total_seconds()
            require(abs(elapsed-b['wall_seconds'])<.1 and b['wall_seconds']+1e-6>=max(q['latency_seconds'] for q in qs),'Inconsistent batch clocks')
            require(min(q['latency_seconds'] for q in qs)+1e-6>=b['prefix_stage_wall_seconds']+f['wall_seconds']+b['controller_stage_wall_seconds'],'Shared paid work excluded')
            delay=max(delay,trace_check(b,expected_requests));batches_all.append(b)
        require(not mapping and (not uses or sorted(seen)==list(range(len(ids)))),'Unmatched choices/features')
    require(m['counts']=={'queries':len(items),'batches':len(batches_all),'errors':0},'Counts differ')
    shuffled=configurations();random.Random(42).shuffle(shuffled);expected=[]
    for block in range(len(ids)//8):
        rotation=7*block%len(shuffled)
        expected.extend(f'block{block}:{c["name"]}:0' for c in shuffled[rotation:]+shuffled[:rotation])
    require([b['batch_id'] for b in sorted(batches_all,key=lambda b:utc(b['admitted_at_utc']))]==expected,'Counterbalanced order changed')
    return batches_all,{'questions':len(ids),'configurations':len(cells),'queries':len(items),
        'grades_reproduced':check_grades(items,actions,official,'numeric_v2'),'maximum_prediction_difference':difference,
        'maximum_finish_to_resolve_seconds':delay,'manifest_sha256':digest(directory/'manifest.json')}


def tensors(path):
    raw=Path(path).read_bytes();require(8<len(raw)<64*1024**2,'Unexpected adapter size; never load pretrained weights here')
    size=struct.unpack('<Q',raw[:8])[0];require(0<size<1024**2 and 8+size<len(raw),'Invalid adapter header')
    header=json.loads(raw[8:8+size]);payload=memoryview(raw)[8+size:];out={}
    for name,row in header.items():
        if name=='__metadata__':continue
        require(row['dtype']=='F32' and row['shape'] and all(type(v) is int and v>0 for v in row['shape']),'Unexpected trainable tensor')
        start,end=row['data_offsets'];require(0<=start<end<=len(payload) and end-start==4*math.prod(row['shape']),'Invalid adapter offsets')
        out[name]=np.frombuffer(payload[start:end],dtype='<f4').reshape(row['shape']).copy()
        require(np.isfinite(out[name]).all(),'Nonfinite trained weights')
    return out


def model_record(folder,fit_questions,seed,source_commit):
    record=json.loads((folder/'controller.json').read_text());path=folder/'adapter_and_head.safetensors'
    require(digest(path)==record['adapter_and_head_sha256'] and record['training_questions']==fit_questions and
        record['rank']==8 and record['alpha']==16. and record['epochs']==4 and record['seed']==seed and
        record['controller_dtype']=='bfloat16' and record['acting_reasoner_modified'] is False and
        record['frozen_base_gradients_absent'] is True and len(record['adapter_modules'])==56,'Changed fixed LoRA fitting design')
    for field,name in (('source_sha256','lora_value_controller.py'),('math_source_sha256','lora_value_math.py')):
        expected=hashlib.sha256(subprocess.check_output(['git','show',source_commit+':scripts/'+name])).hexdigest()
        require(record[field]==expected,'Changed executed fitting source')
    weights=tensors(path);require(len(weights)==118 and set(weights)==set(record['optimizer_parameter_names']) and
        all('.lora_' in k or k.startswith('head.') for k in weights),'Frozen backbone entered stored/optimized parameters')
    require(sum(v.size for v in weights.values())==record['trainable_parameters'],'Trainable parameter count differs')
    for field,name in (('norm_weight','norm.weight'),('norm_bias','norm.bias'),('linear1_weight','linear1.weight'),
        ('linear1_bias','linear1.bias'),('linear2_weight','linear2.weight'),('linear2_bias','linear2.bias')):
        require(np.array_equal(np.array(record['value_head'][field]),weights['head.'+name]),'JSON head differs from actual trained tensor')
    require(record['value_head']['norm_eps']==1e-5 and len(record['history'])==4 and
        all(h['epoch']==i+1 and h['minibatch_steps']==math.ceil(len(fit_questions)/8) and
            math.isfinite(h['loss']) and h['elapsed_seconds']>0 for i,h in enumerate(record['history'])),
        'Changed fitting steps or nonfinite optimization history')
    return record


def audit_training(root,registry):
    package=Path('artifacts/joint-voc-20261111/run/training');old=Path('artifacts/joint-voc-20261111/previous-action-training-items.json')
    require(digest(old)==registry['cached_training_sha256'],'Old fitting labels changed')
    manifest,items,partitions=design(package,old);commit=(root.parent/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    report=json.loads((root/'model/TRAINING_REPORT.json').read_text());predicted=json.loads((root/'model/OOF_PREDICTIONS.json').read_text())
    require(report['independent_test_outcomes_used'] is False and report['hyperparameters_selected_using_validation_or_test'] is False and
        report['acting_reasoner_modified'] is False and set(predicted)=={r['state']['problem_id'] for r in items[384:]},'Changed held-training prediction membership')
    maximum=0.
    for number,fold in enumerate(partitions):
        folder=root/'model'/f'outer-{number}';model=model_record(folder,[items[i]['question_key'] for i in fold['fit']],42+number,commit)
        held=fold['validation'];vectors=np.load(folder/'held-features.npy',allow_pickle=False)
        require(vectors.shape==(32,1024) and vectors.dtype==np.float32 and np.isfinite(vectors).all(),'Invalid OOF features')
        saved=report['outer_folds'][number]
        require(saved['held_blocks']==fold['held_blocks'] and saved['held_problem_ids']==[items[i]['state']['problem_id'] for i in held] and
            saved['fit_controller_sha256']==digest(folder/'controller.json'),'Changed outer split or artifact')
        for i,vector in zip(held,vectors):
            got=predict_head(model,items[i]['state'],vector);expected=predicted[items[i]['state']['problem_id']]
            for action,value in got.items():
                require(abs(value['probability']-expected[action]['probability'])<=1e-6,'OOF probability did not reproduce')
                maximum=max(maximum,max_numeric_difference(value,expected[action]))
    require(maximum<=.001,'OOF token-value roundoff exceeded tolerance')
    final=model_record(root/'model/final',[r['question_key'] for r in items],42,commit)
    require(digest(root/'model/controller.json')==digest(root/'model/final/controller.json') and
        digest(root/'model/adapter_and_head.safetensors')==final['adapter_and_head_sha256'],'Final deployment copy changed')
    ids=list(range(384,512))
    require(max_numeric_difference(scores(items,predicted,ids),report['oof_prediction_scores'])<1e-10 and
        max_numeric_difference(accuracy_only_diagnostic(items,predicted,ids),report['accuracy_only_training_diagnostic'])<1e-10,
        'Training-only diagnostics changed')
    for name,sha in report['input_sha256'].items():require(digest(name)==sha,'Training source bytes changed')
    resources=attach_resources({},read_jsonl(package/'resource-batches.jsonl'),predicted,items,ids,final['gpu_usd_per_hour'])
    resource_difference=max(max_numeric_difference(final[k],v) for k,v in resources.items())
    require(resource_difference<1e-7,'Resource/risk calibration did not reproduce')
    return final,{'questions':512,'old_fit_only_questions':384,'outer_validation_questions':128,'outer_folds':4,
        'pretrained_backbone_modified':False,'maximum_oof_numeric_difference':maximum,
        'oof_probability_tolerance':1e-6,'oof_token_tolerance':.001,'resource_numeric_difference':resource_difference,
        'trainable_parameters':final['trainable_parameters'],'all_optimization_artifacts_verified':True}


def audit(root,choice_commit,official_train):
    import pyarrow.parquet as pq
    root=Path(root);public=root.parent;registry=json.loads(REGISTRY.read_text());sealed=require_committed_files(seal_paths(public),choice_commit)
    require(digest(official_train)==registry['official_train_parquet_sha256'],'Official gold snapshot changed')
    for name,sha in registry['cohort_sha256'].items():require(digest(REGISTRY.parent/name)==sha,'Cohort changed')
    for path,sha in registry['config_sha256'].items():require(digest(path)==sha,'Configuration changed')
    for path,sha in registry['exclusion_sources_sha256'].items():require(digest(path)==sha,'Historical exclusion input changed')
    price=json.loads((public/'ACTIVE_PRICE.json').read_text());snapshot=json.loads((public/'PRICE_BEFORE.json').read_text())
    require(verify(snapshot,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,'Official SKU rates do not reproduce')
    execution=json.loads((root/'study-plan.json').read_text());guard=json.loads((public/'BUDGET_GUARD.json').read_text())
    prior=json.loads((public/'PRIOR_SESSION_CLOSEOUT.json').read_text());bundle=json.loads((public/'SOURCE_BUNDLE.json').read_text())
    commit=(public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(execution['source_commit']==bundle['source_commit']==commit and execution['source_archive_sha256']==bundle['archive_sha256'] and
        execution['price_sha256']==digest(public/'ACTIVE_PRICE.json') and execution['prior_closed_ledger_sha256']==prior['previous_account_sha256'] and
        execution['prior_closed_planning_usd']==prior['closed_planning_usd']==guard['prior_closed_planning_usd'] and
        execution['prior_planning_with_reserve_usd']==guard['prior_planning_with_reserve_usd'] and
        execution['project_total_limit_usd']==55 and execution['allowance_reset'] is False and
        execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600 and
        0<execution['provider_deadline_epoch']-execution['provider_start_epoch']<=10800 and
        execution['prior_planning_with_reserve_usd']+(execution['provider_deadline_epoch']-execution['provider_start_epoch'])*execution['hourly_guard_usd']/3600<=54.75,
        'Expense history, source bundle or independent deadlines changed')
    require(0<=execution['provider_start_epoch']-utc(snapshot['retrieved_at_utc']).timestamp()<=7200,'Price snapshot stale')
    model,training=audit_training(root,registry);require(model['gpu_usd_per_hour']==price['gpu_usd_per_hour'],'Controller rate changed')
    require(digest(V2)==registry['frozen_v2_controller_sha256'],'Frozen previous controller changed')
    models={'joint_v2':json.loads(V2.read_text()),'lora':model};official={'train':pq.read_table(official_train).to_pylist()}
    freeze=json.loads((root/'MODEL_FREEZE.json').read_text());done=json.loads((root/'completed.json').read_text());lock=json.loads((root/'TEST_SIZE_LOCK.json').read_text())
    require(done['status']=='complete' and (root/'exit_code.txt').read_text().strip()=='0' and
        freeze['controller_sha256']==done['controller_sha256']==digest(root/'model/controller.json') and
        freeze['adapter_and_head_sha256']==done['adapter_and_head_sha256']==digest(root/'model/adapter_and_head.safetensors') and
        freeze['any_heldout_generation_started'] is False and freeze['acting_reasoner_modified'] is False,'Frozen model or completion changed')
    require(lock==json.loads(json.dumps(test_size(lock['timing8_seconds'],lock['remaining_seconds']))) and
        lock['questions']==done['questions_per_configuration'],'Time-only size rule changed')
    require(utc(freeze['frozen_at_utc'])<utc(json.loads((root/'test-phase.json').read_text())['started_at_utc']) and
        utc(done['finished_at_utc']).timestamp()<=execution['guest_deadline_epoch'],'Freeze or finish outside protected interval')
    timing_batches,timing=audit_evaluation(root,'timing8',models,official,registry)
    require(abs(json.loads((root/'timing8/manifest.json').read_text())['wall_s']-lock['timing8_seconds'])<1e-9,'Timing used for planning changed')
    batches,test=audit_evaluation(root,'test',models,official,registry,True)
    summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour'])
    return {'status':'passed','fixture_only':False,'raw_files_rewritten':False,'source_sha256':digest(__file__),
        'price':price,'training':training,'timing':timing,'test':test,'summary':summary,
        'primary_configuration':PRIMARY,'primary_baseline':BASELINE,
        'secondary_baselines':[c['configuration_id'] for c in configurations() if c['family']=='joint_v2'],
        'checkpoint_pairing':checkpoint_pairing(batches,PRIMARY,BASELINE),'choice_seal_commit':choice_commit,
        'sealed_files':sealed,'scope':'Separate prospective LoRA confirmation; all exact token/action/feature/grade and paid-resource records retained.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','choice-commit','official-train','output'):parser.add_argument('--'+name,required=True)
    a=parser.parse_args();report=audit(a.root,a.choice_commit,a.official_train)
    with Path(a.output).open('x') as h:h.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'test':report['test'],'training':report['training']}))

