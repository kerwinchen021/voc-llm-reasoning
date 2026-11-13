"""Audit six-action causal choices, original golds and physical GPU ledgers."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import numpy as np
from scripts.audit_batch_study import token_hash,trace_check
from scripts.audit_budget_trial import CORE_SHA,require_committed_files
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import check_grades,max_numeric_difference
from scripts.collect_joint_v2 import context_plans,requested_actions
from scripts.cost_latency_metrics import summarize_batches
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,SPECS,VALUE_FAMILIES,available
from scripts.measure_joint_actions_v2 import configurations,select,OLD,OLD_BATCH
from scripts.run_joint_v2 import test_size
from scripts.semantic_features import prefix_hash,MODEL,REVISION
from scripts.verify_resource_prices import utc
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State,eligible,verification


def source_check(root,m,filename,expected_commit=None):
    commit=expected_commit or (root.parent/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(m['git_commit']==commit and m['source_sha256']==CORE_SHA and not m['fixture_only'],'Changed solver/source')
    for name,sha in {filename:m['source_script_sha256'],**m.get('supporting_source_sha256',{})}.items():
        require(hashlib.sha256(subprocess.check_output(['git','show',commit+':scripts/'+name])).hexdigest()==sha,'Changed executed helper '+name)
    backend=m['model'];require(backend['model_id']==MODEL and backend['resolved_revision']==REVISION and
        backend['backend']=='vllm' and backend['dtype']=='float16' and not backend['prefix_caching'] and backend['device']=='cuda','Changed inference runtime')
    require(m['graders']==['numeric_v2'] and m['verification_protocol']==2 and m['run_config']['answer_budget']==4096 and
        m['run_config']['seeds']==[42],'Changed grading/sampling')


def ledger(q,repeat=0,deployment=True,*,run_seed=42):
    s=State.from_dict(q['state']);r=q['action_record'];c=r['cost'];d=q['decision'];action=d['action'];budget=d['budget']
    require(s.id==r['state_id'] and s.problem_id==r['problem_id'] and s.remaining==5632 and s.prefix_seed==run_seed and
        0<len(s.reasoning)<=256 and s.finish_reason in ('length','think_end'),'Changed state identity')
    require(action in eligible(s,max(1,budget),4096,[action]),'Ineligible action')
    seed=derived_seed(run_seed,s.id,f'rollout:{repeat}')
    require(r['seed']==seed and r['action']==action and not r['fixture_only'] and r['error'] is None and c['complete'] and
        r['status'] in ('ok','invalid_answer','premature_eos') and q['correct']==r['correct'] and type(r['correct']) is bool,'Invalid action/grade')
    continuation,answer=r['continuation'],r['answer'];prefix=d['intervention_prefix_token_ids']
    if action=='RESTART':require(prefix and prefix!=list(s.prompt+s.reasoning),'Restart did not use independent prompt')
    elif action=='VERIFY':
        require(prefix[:len(s.prompt+s.reasoning)]==list(s.prompt+s.reasoning) and len(prefix)>len(s.prompt+s.reasoning),'Verification omitted feedback tokens')
    else:require(prefix==list(s.prompt+s.reasoning),'Original prefix changed')
    check=verification(s.text) if action=='VERIFY' else None
    require(r['verification']==d['verification']==check,'Verifier result changed')
    require(bool(continuation)==(action!='STOP'),'Unexpected continuation')
    requests=[(token_hash(s.prompt),256,derived_seed(run_seed,s.problem_id,'checkpoint'),True,len(s.reasoning))] if deployment else []
    if continuation:
        require(0<len(continuation['token_ids'])<=budget and r['intervention_prefix_token_ids']==prefix+continuation['token_ids'],'Changed continuation prefix/allowance')
        requests.append((token_hash(prefix),budget,derived_seed(seed,s.id,'continuation'),True,len(continuation['token_ids'])))
    if answer:
        require(0<len(answer['token_ids'])<=4096,'Changed final answer allowance')
        final=prefix+(continuation['token_ids'] if continuation else [])+r['finalization_token_ids']
        requests.append((token_hash(final),4096,derived_seed(seed,s.id,'answer'),False,len(answer['token_ids'])))
    else:require(r['status']=='premature_eos' and continuation['finish_reason']=='eos' and not r['correct'],'Unrecorded missing answer')
    gens=[g for g in (continuation,answer) if g];generated=sum(len(g['token_ids']) for g in gens)
    submitted=(len(prefix) if continuation else 0)+(len(final) if answer else 0)
    require(c['generated_tokens']==generated and c['input_tokens_submitted']==submitted and c['inference_calls']==len(gens),'Token ledger differs')
    require(c['tool_calls']==int(action=='VERIFY') and (action=='VERIFY' or c['tool_s']==0),'Tool ledger differs')
    require(all(math.isfinite(c[k]) and c[k]>=0 for k in ('inference_s','solver_s','tool_s')) and
        abs(c['inference_s']-sum(g['elapsed_s'] for g in gens))<1e-7,'Invalid measured timings')
    if deployment:
        require(q['full_generated_tokens']==len(s.reasoning)+generated and q['repeat']==0 and q['state_id']==s.id and
            q['problem_id']==s.problem_id and not q['fixture_only'],'Deployment token/identity mismatch')
        require(q['latency_seconds']+1e-6>=s.prefix_wall_s+c['solver_s']+d['controller_s'],'Sunk prefix/controller/solver time excluded')
    return requests


def checkpoint_pairing(batches,primary,baseline):
    """Expose online checkpoint nondeterminism without replacing any outcome."""
    by_config={}
    for b in batches:
        rows=by_config.setdefault(b['configuration_id'],{})
        for q in b['queries']:
            key=q['problem_id'];require(key not in rows,'Duplicate pairing question');rows[key]=q
    reference=by_config[baseline];summary={};discordant=[]
    fields=('prompt','reasoning','text','finish_reason','remaining','prefix_seed')
    for name,rows in by_config.items():
        require(rows.keys()==reference.keys(),'Checkpoint pairing questions differ')
        mismatched=[]
        for key,q in rows.items():
            same=all(q['state'][f]==reference[key]['state'][f] for f in fields)
            if not same:mismatched.append(key)
            if name==primary and q['correct']!=reference[key]['correct']:
                discordant.append({'problem_id':key,'candidate_correct':q['correct'],
                    'baseline_correct':reference[key]['correct'],'checkpoint_identical':same})
        summary[name]={'questions':len(rows),'identical_checkpoints':len(rows)-len(mismatched),'mismatched_problem_ids':mismatched}
    return {'scope':'Whole-policy online measurements regenerate each checkpoint. All mismatches and discordant outcomes remain in reported metrics; no retries or exclusions.',
        'baseline':baseline,'primary':primary,'configurations':summary,'primary_discordant_questions':discordant,'questions_dropped':0}


def audit_evaluation(root,name,models,official,registry,sealed=False):
    directory=root/name;m=json.loads((directory/'manifest.json').read_text());source_check(root,m,'measure_joint_actions_v2.py')
    require(m['purpose']=='joint_voc_v2_evaluation' and m['status']=='complete' and m['service_mode']=='continuous' and
        m['accuracy_used_for_runtime_planning'] is False and m['run_config']['purpose']==('evaluation' if sealed else 'development'),'Invalid evaluation role')
    cells=sorted(configurations(),key=lambda c:c['configuration_id']);require(cells==m['configurations'],'Changed grid')
    require(all(v['solver_model']==m['model'] for v in models.values()),'Frozen model/runtime mismatch')
    require(m['model_sha256']=={'original':digest(OLD),'previous':digest(OLD_BATCH),'joint':digest(root/'model/controller.json')},'Changed controller artifact')
    bank=next((f for f,sha in registry['cohort_sha256'].items() if sha==m['dataset']['sha256']),None)
    require(bank and (bank.startswith('test') if sealed else bank=='timing8.jsonl'),'Unregistered question bank')
    ids=[r['id'] for r in read_jsonl(Path('examples/cohorts/joint-voc-20261111')/bank)];random.Random(42).shuffle(ids)
    require(ids==m['dataset']['ids'],'Question order changed')
    batches_all=[];items=[];actions=[];difference=0.;delay=0.
    for cell in cells:
        folder=directory/cell['name'];choices=read_jsonl(folder/'states.jsonl');batches=read_jsonl(folder/'batches.jsonl')
        mapping={(r['batch_id'],r['state_id']):r for r in choices};require(len(mapping)==len(choices)==len(ids),'Lost/duplicate choices')
        uses=(cell['family']=='previous' and models['previous']['encoder']['family']=='semantic') or (
            cell['family'] in ('joint','ablation') and models['joint']['encoder']['family']=='semantic_math')
        vectors=np.load(folder/'features.npy',allow_pickle=False) if uses else np.zeros((len(ids),1024),np.float32)
        require(vectors.shape==(len(ids),1024) and vectors.dtype==np.float32 and np.isfinite(vectors).all(),'Invalid causal features')
        require(len(batches)==len(ids)//8,'Missing batches');seen=[]
        for block,b in enumerate(batches):
            bid=f'block{block}:{cell["name"]}:0';qs=b['queries'];states=[State.from_dict(q['state']) for q in qs]
            require(b['batch_id']==bid and b['block_index']==block and b['configuration']==cell and b['configuration_id']==cell['configuration_id'] and
                b['status']=='complete' and not b['fixture_only'] and b['gpu_count']==1 and b['actual_batch_size']==b['requested_batch_size']==8 and
                b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines'],'Changed physical batch')
            require([s.problem_id for s in states]==ids[8*block:8*(block+1)],'Changed batch membership')
            if sealed:require(not set(models['joint']['training_questions'])&{' '.join(s.question.split()) for s in states},'Train/test overlap')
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


def audit_training(root,model,official,registry):
    directory=root/'training';m=json.loads((directory/'manifest.json').read_text());source_check(root,m,'collect_joint_v2.py')
    require(m['purpose']=='joint_voc_v2_training' and m['status']=='complete' and m['old_feature_forward_calls']==0 and
        m['dataset']['sha256']==registry['cohort_sha256']['train128.jsonl'],'Invalid new training role')
    old_path=Path('artifacts/joint-voc-20261111/previous-action-training-items.json')
    require(digest(old_path)==m['old_training_sha256']==registry['old_action_training_snapshot_sha256'],'Changed old training labels')
    old=json.loads(old_path.read_text())['items'];new=json.loads((directory/'new-training-items.json').read_text())
    require(len(old)==384 and len(new)==128 and model['training_questions']==[r['question_key'] for r in old+new] and
        len(set(model['training_questions']))==512,'Changed training membership')
    require(digest(directory/'old-features.npy')==registry['cached_old_features_sha256'],'Old features recollected/changed')
    for name,n in (('old-features.npy',384),('new-features.npy',128)):
        v=np.load(directory/name,allow_pickle=False);require(v.shape==(n,1024) and v.dtype==np.float32 and np.isfinite(v).all(),'Invalid cached feature shape')
    prefixes=read_jsonl(directory/'prefix-states.jsonl');require([r['state'] for r in prefixes]==[r['state'] for r in new] and
        all(r['prefix_sha256']==prefix_hash(State.from_dict(r['state'])) for r in prefixes),'Training prefixes changed')
    batches=read_jsonl(directory/'resource-batches.jsonl');require(len(batches)==608,'Lost training contexts')
    uniform={};items=[];actions=[];contexts=[]
    for block in range(16):contexts.extend((block,*p) for p in context_plans(block))
    require([(b['block_index'],b['kind'],b['target_action_id'],b['repeat']) for b in batches]==contexts,'Changed training context order')
    for b in batches:
        block,kind,target,repeat=b['block_index'],b['kind'],b['target_action_id'],b['repeat'];qs=b['queries'];states=[State.from_dict(q['state']) for q in qs]
        require([q['state'] for q in qs]==[r['state'] for r in new[8*block:8*(block+1)]],'Paired prefix drift')
        require(b['feature_stage']['gpu_forward_calls']==8 and b['feature_stage']['prefix_sha256']==[prefix_hash(s) for s in states],'Missing training feature record')
        requested=requested_actions(kind,target,repeat,block)
        for i,(q,s,a) in enumerate(zip(qs,states,requested)):
            chosen=a if a in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP';d=q['decision']
            require(d['requested_action_id']==a and d['action_id']==chosen and (d['action'],d['budget'])==SPECS[chosen] and q['repeat']==repeat,'Changed action eligibility/fallback')
            ledger(q,repeat,deployment=False);items.append({'state':q['state']});actions.append(q['action_record'])
            if kind=='uniform' and target in available(s):uniform.setdefault((8*block+i,target),[]).append(q['action_record'])
        require(b['action_wall_seconds']+1e-6>=max(q['latency_seconds'] for q in qs),'Training clocks inconsistent')
        total=b['prefix_wall_seconds']+b['feature_stage']['wall_seconds']+b['action_wall_seconds']
        require(abs(total-b['equivalent_full_batch_seconds'])<1e-7,'Counterfactual equivalent resources changed')
    for i,r in enumerate(new):
        require(set(r['observed'])==set(available(State.from_dict(r['state']))),'Missing eligible action labels')
        for a,label in r['observed'].items():
            rows=uniform.pop((i,a),[]);require(len(rows)==4,'Missing four uniform-only paired labels')
            expected=[np.mean([v['correct'] for v in rows]),np.mean([v['cost']['generated_tokens'] for v in rows])/1024,np.mean([v['cost']['input_tokens_submitted'] for v in rows])/1024]
            require(np.max(abs(np.array(expected)-label))<1e-12,'Changed labels or mixed outcomes reused')
    require(not uniform and m['counts']=={'queries':4864,'batches':608,'errors':0},'Training totals differ')
    report=json.loads((root/'model/TRAINING_REPORT.json').read_text())
    for source,sha in report['input_sha256'].items():require(digest(old_path if Path(source).name==old_path.name else directory/Path(source).name)==sha,'Training fit input changed')
    held=[q for f in report['nested_outer_folds'] for q in f['held_question_keys']]
    require(len(held)==128 and set(held)=={r['question_key'] for r in new} and report['independent_evaluation_labels_used_for_fitting'] is False,'Changed nested validation')
    require(report['selected']==min(report['selection_grid'],key=lambda r:(r['selection_score'],VALUE_FAMILIES.index(r['feature_family']),-r['ridge_alpha'])),'Training-only selection changed')
    return {'training_questions':512,'fresh_training_questions':128,'resource_batches':608,'grades_reproduced':check_grades(items,actions,official,'numeric_v2'),
        'old_feature_forward_calls':0,'nested_outer_questions':128,'input_hashes_match':True,'manifest_sha256':digest(directory/'manifest.json')}


def audit(root,choice_commit,official_train):
    import pyarrow.parquet as pq
    from scripts.import_joint_v2_archive import seal_paths
    root=Path(root);registry=json.loads(Path('examples/cohorts/joint-voc-20261111/manifest.json').read_text())
    require(digest(official_train)==registry['official_train_parquet_sha256'],'Pinned gold data changed')
    sealed=require_committed_files(seal_paths(root.parent),choice_commit)
    official={'train':pq.read_table(official_train).to_pylist()};model=json.loads((root/'model/controller.json').read_text())
    models={'original':json.loads(OLD.read_text()),'previous':json.loads(OLD_BATCH.read_text()),'joint':model}
    models['previous']['gpu_usd_per_hour']=model['gpu_usd_per_hour']
    price=json.loads(Path('artifacts/joint-voc-20261111/ACTIVE_PRICE.json').read_text())
    from scripts.global_gpu_profiles import verify
    public=Path('artifacts/joint-voc-20261111');snapshot=json.loads((public/'PRICE_BEFORE.json').read_text())
    require(verify(snapshot,price['region'],price['machine_type'],price['gpu_type'],price['zone'])==price,
        'Regional hardware/resource rates do not reproduce from official SKUs')
    execution=json.loads((root/'study-plan.json').read_text());active=json.loads((public/'ACTIVE_RUN.json').read_text())
    bundle=json.loads((public/'SOURCE_BUNDLE.json').read_text());commit=(root.parent/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(execution['source_commit']==bundle['source_commit']==active['source_commit']==commit and
        execution['source_archive_sha256']==bundle['archive_sha256'] and execution['price_sha256']==digest(public/'ACTIVE_PRICE.json'),
        'Executed allocation/source bundle/price changed')
    require(execution['project_total_limit_usd']==55 and execution['allowance_reset'] is False and
        execution['prior_conservative_project_planning_usd']>=41.910252621349656 and
        execution['hourly_guard_usd']>=price['conservative_hourly_guard_usd'] and
        0<execution['provider_deadline_epoch']-execution['provider_start_epoch']<=36000 and
        execution['guest_deadline_epoch']<=execution['provider_deadline_epoch']-600 and
        execution['prior_conservative_project_planning_usd']+math.ceil(execution['provider_deadline_epoch']-execution['provider_start_epoch'])*execution['hourly_guard_usd']/3600<55,
        'Cumulative execution budget or independent deadlines changed')
    require(0<=execution['provider_start_epoch']-utc(snapshot['retrieved_at_utc']).timestamp()<=7200,'Allocation price snapshot stale')
    require(model['gpu_usd_per_hour']==price['gpu_usd_per_hour'],'Regional price changed')
    complete=json.loads((root/'completed.json').read_text());freeze=json.loads((root/'MODEL_FREEZE.json').read_text());lock=json.loads((root/'TEST_SIZE_LOCK.json').read_text())
    require(complete['status']=='complete' and (root/'exit_code.txt').read_text().strip()=='0' and
        freeze['controller_sha256']==complete['controller_sha256']==digest(root/'model/controller.json') and freeze['any_heldout_generation_started'] is False,'Freeze or completion changed')
    require(lock==json.loads(json.dumps(test_size(lock['timing8_wall_seconds'],lock['remaining_seconds']))) and lock['questions']==complete['questions_per_configuration'],'Size lock changed')
    require(utc(freeze['frozen_at_utc'])<utc(json.loads((root/'test-phase.json').read_text())['started_at_utc']),'Freeze occurred after test')
    training=audit_training(root,model,official,registry);_,timing=audit_evaluation(root,'timing8',models,official,registry)
    batches,test=audit_evaluation(root,'test',models,official,registry,sealed=True)
    require(test['questions']==lock['questions'],'Wrong test cohort size')
    require(utc(json.loads((root/'test/manifest.json').read_text())['finished_at_utc']).timestamp()<=execution['guest_deadline_epoch'],
        'Evaluation exceeded its registered guest deadline')
    primary=MODEL+'::JointVoC_v2_guarded_cost_1_latency_1_batch_8';baseline=MODEL+'::Fixed_512_batch_8'
    return {'status':'passed','training':training,'timing':timing,'test':test,'price':price,
        'checkpoint_pairing':checkpoint_pairing(batches,primary,baseline),
        'execution_budget':{'status':'passed','source_commit':commit,'source_bundle_sha256':digest(public/'SOURCE_BUNDLE.json'),
            'prior_conservative_planning_usd':execution['prior_conservative_project_planning_usd'],
            'project_total_limit_usd':55,'allowance_reset':False,'independent_provider_guest_deadlines_verified':True},
        'summary':summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour']),
        'raw_files_rewritten':False,'choice_seal_commit':choice_commit,'committed_causal_files_sha256':sealed,'source_sha256':digest(__file__),
        'primary_configuration':primary,'primary_baseline':baseline,
        'scope':'Fresh question-held-out train-split confirmation; one serving repeat. Dense empirical envelopes exploratory; no universal superiority claim.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','choice-commit','official-train','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=audit(a.root,a.choice_commit,a.official_train);Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':r['status'],'test':r['test']}))
