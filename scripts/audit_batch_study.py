"""Reproduce sealed batch decisions, grades, token and physical-resource ledgers."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess

import numpy as np

from scripts.audit_budget_trial import CORE_SHA, require_committed_files
from scripts.audit_compare_study import digest, require
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.cost_latency_metrics import summarize_batches
from scripts.import_batch_archive import seal_paths
from scripts.measure_batch_voc import configurations, select
from scripts.run_batch_study import test_size
from scripts.semantic_features import prefix_hash, MODEL, REVISION
from scripts.verify_resource_prices import verify, utc
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def token_hash(tokens):
    return hashlib.sha256(json.dumps(list(tokens), separators=(',', ':')).encode()).hexdigest()


def ledger(query, budget, repeat=0, deployment=True):
    state = State.from_dict(query['state']); row = query['action_record']; cost = row['cost']
    require(state.id == row['state_id'] and state.problem_id == row['problem_id'], 'Changed action identity')
    require(state.remaining == 5632 and state.prefix_seed == 42 and 0 < len(state.reasoning) <= 256 and
            state.finish_reason in ('length', 'think_end'), 'Changed checkpoint')
    require(budget >= 0 and (not budget or state.finish_reason == 'length'), 'Ineligible continuation')
    seed = derived_seed(42, state.id, f'rollout:{repeat}')
    require(row['seed'] == seed and row['fixture_only'] is False and row['error'] is None and
            row['status'] in ('ok', 'invalid_answer', 'premature_eos') and cost['complete'], 'Invalid real action')
    require(row['action'] == ('CONTINUE' if budget else 'STOP') and row['verification'] is None,
            'Changed intervention')
    require(query['correct'] == row['correct'] and type(row['correct']) is bool, 'Changed grade')
    continuation, answer = row['continuation'], row['answer']; prefix = list(state.prompt + state.reasoning)
    require(bool(continuation) == bool(budget), 'Missing or extra continuation')
    requests = [(token_hash(state.prompt), 256, derived_seed(42, state.problem_id, 'checkpoint'), True, len(state.reasoning))]
    if continuation:
        require(len(continuation['token_ids']) <= budget and row['intervention_prefix_token_ids'] == prefix + continuation['token_ids'],
                'Changed exact continuation prefix/allowance')
        requests.append((token_hash(prefix), budget, derived_seed(seed, state.id, 'continuation'), True, len(continuation['token_ids'])))
    if answer:
        require(len(answer['token_ids']) <= 4096, 'Changed final answer allowance')
        final_prefix = prefix + (continuation['token_ids'] if continuation else []) + row['finalization_token_ids']
        requests.append((token_hash(final_prefix), 4096, derived_seed(seed, state.id, 'answer'), False, len(answer['token_ids'])))
    else:
        require(row['status'] == 'premature_eos' and continuation['finish_reason'] == 'eos' and not row['correct'],
                'Silent missing final answer')
    generated = sum(len(g['token_ids']) for g in (continuation, answer) if g)
    submitted = (len(prefix) if continuation else 0) + (len(final_prefix) if answer else 0)
    require(cost['generated_tokens'] == generated and cost['input_tokens_submitted'] == submitted and
            cost['inference_calls'] == int(continuation is not None) + int(answer is not None), 'Token/call ledger mismatch')
    for k in ('inference_s', 'solver_s', 'tool_s'):
        require(math.isfinite(cost[k]) and cost[k] >= 0, 'Invalid timing')
    require(cost['tool_calls'] == 0 and cost['tool_s'] == 0 and
            abs(cost['inference_s'] - sum(g['elapsed_s'] for g in (continuation, answer) if g)) < 1e-7,
            'Changed generation/tool ledger')
    if deployment:
        require(query['full_generated_tokens'] == len(state.reasoning) + generated and query['repeat'] == 0 and
                query['state_id'] == state.id and query['problem_id'] == state.problem_id and not query['fixture_only'],
                'Deployment identity/token mismatch')
        require(query['latency_seconds'] + 1e-6 >= state.prefix_wall_s + cost['solver_s'] + query['decision']['controller_s'],
                'Prefix/controller/solver time excluded')
    return requests


def trace_check(batch, expected):
    submissions = {}; finished = {}; delays = []
    for event in batch['engine_trace']:
        key = event['request_id']
        if event['event'] == 'submitted':
            require(key not in submissions and event['submitted_s'] >= event['enqueued_s'], 'Duplicate/invalid engine request')
            submissions[key] = event
        else:
            require(event['event'] == 'finished' and key in submissions and key not in finished, 'Unexpected completion')
            require(event['finished_s'] >= submissions[key]['submitted_s'] and event['resolved_s'] >= event['finished_s'], 'Invalid completion clock')
            finished[key] = event; delays.append(event['resolved_s'] - event['finished_s'])
    require(submissions.keys() == finished.keys(), 'Unfinished engine request')
    observed = Counter((e['prefix_sha256'], e['budget'], e['seed'], e['reasoning'], finished[k]['token_count'])
                       for k, e in submissions.items())
    require(observed == Counter(expected), 'Submitted exact prefixes/budgets/seeds or completed tokens differ')
    return max(delays, default=0.)


def source_check(root, manifest):
    commit = (root.parent / 'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(manifest['git_commit'] == commit and manifest['source_sha256'] == CORE_SHA and not manifest['fixture_only'],
            'Changed source/fixture provenance')
    for name, sha in {'measure_batch_voc.py': manifest['source_script_sha256'],
                      **manifest.get('supporting_source_sha256', {})}.items():
        payload = subprocess.check_output(['git', 'show', commit + ':scripts/' + name])
        require(hashlib.sha256(payload).hexdigest() == sha, 'Executed helper differs from Git')
    backend = manifest['model']
    require(backend['model_id'] == MODEL and backend['resolved_revision'] == REVISION and backend['backend'] == 'vllm' and
            backend['dtype'] == 'float16' and not backend['prefix_caching'] and backend['device'] == 'cuda',
            'Changed solver/runtime')
    require(manifest['graders'] == ['numeric_v2'] and manifest['verification_protocol'] == 2 and
            manifest['run_config']['answer_budget'] == 4096 and manifest['run_config']['seeds'] == [42], 'Changed grading/sampling')


def audit_evaluation(root, name, models, official, registry, sealed=False):
    directory = root / name; manifest = json.loads((directory / 'manifest.json').read_text())
    source_check(root, manifest)
    require(manifest['purpose'] == 'batch_voc_evaluation' and
            manifest['run_config']['purpose'] == ('evaluation' if sealed else 'development'), 'Changed evaluation role')
    require(manifest['status'] == 'complete' and manifest['service_mode'] == 'continuous' and
            manifest['accuracy_used_for_runtime_planning'] is False, 'Incomplete/changed evaluation')
    cells = sorted(configurations(), key=lambda c: c['configuration_id'])
    require(cells == manifest['configurations'], 'Configuration grid changed')
    require(all(model['solver_model'] == manifest['model'] for model in models.values()), 'Controller solver mismatch')
    hashes = {'original': digest('artifacts/budget-large-20261109/run/controller.json'),
              'secondary': digest('artifacts/full-budget-selection-20261109/controller.json'), 'refit': digest(root / 'model/controller.json')}
    require(manifest['model_sha256'] == hashes, 'Model bytes changed')
    bank = next((f for f, sha in registry['cohort_sha256'].items() if sha == manifest['dataset']['sha256']), None)
    require(bank and (bank.startswith('test') if sealed else bank == 'timing16.jsonl'), 'Unregistered cohort')
    ids = [r['id'] for r in read_jsonl(Path('examples/cohorts/batch-voc-20261110') / bank)]
    random.Random(42).shuffle(ids); require(ids == manifest['dataset']['ids'], 'Question order changed')
    keys = set(models['refit']['training_questions'])
    total = 0; all_batches = []; actions = []; items = []; max_delay = 0.; max_difference = 0.
    for cell in cells:
        folder = directory / cell['name']; choices = read_jsonl(folder / 'states.jsonl'); batches = read_jsonl(folder / 'batches.jsonl')
        choice_map = {(r['batch_id'], r['state_id']): r for r in choices}
        require(len(choice_map) == len(choices) == len(ids), 'Missing/duplicate choices')
        uses = cell['family'] in ('refit_token', 'batch') and models['refit']['encoder']['family'] == 'semantic'
        vectors = np.load(folder / 'features.npy', allow_pickle=False) if uses else np.zeros((len(ids), 1024), dtype=np.float32)
        require(vectors.shape == (len(ids), 1024) and vectors.dtype == np.float32 and np.isfinite(vectors).all(), 'Invalid feature matrix')
        expected_keys = [(block, offset) for block in range(len(ids) // 8) for offset in range(0, 8, cell['batch_size'])]
        require(len(batches) == len(expected_keys), 'Missing batches')
        seen_features = []
        for batch, (block, offset) in zip(batches, expected_keys):
            bid = f'block{block}:{cell["name"]}:{offset}'
            require(batch['batch_id'] == bid and batch['configuration'] == cell and batch['configuration_id'] == cell['configuration_id'] and
                    batch['status'] == 'complete' and not batch['fixture_only'] and batch['gpu_count'] == 1 and
                    batch['block_index'] == block and batch['actual_batch_size'] == cell['batch_size'] and
                    batch['offline_grading_excluded'] and batch['checkpoint_barrier_shared_with_baselines'], 'Invalid measured batch')
            queries = batch['queries']; require([q['problem_id'] for q in queries] == ids[8*block+offset:8*block+offset+cell['batch_size']], 'Changed batch membership')
            states = [State.from_dict(q['state']) for q in queries]
            if sealed:
                require(not keys & {' '.join(s.question.split()) for s in states}, 'Train/test overlap')
            feature = batch['feature_stage']
            require(feature['gpu_forward_calls'] == (len(queries) if uses else 0) and feature['wall_seconds'] >= 0, 'Feature compute omitted')
            if uses:
                require(feature['prefix_sha256'] == [prefix_hash(s) for s in states], 'Changed feature input prefix')
                indices = [q['decision']['feature_index'] for q in queries]
                require(all(type(i) is int and 0 <= i < len(vectors) for i in indices), 'Invalid feature indices')
                seen_features.extend(indices); embeddings = vectors[indices]
            else:
                require(all(q['decision']['feature_index'] is None for q in queries) and feature['wall_seconds'] == 0., 'Unregistered features')
                embeddings = np.zeros((len(queries), 1024), dtype=np.float32)
            budgets, predictions, resources, _ = select(cell, states, embeddings, models)
            expected_requests = []
            for i, q in enumerate(queries):
                saved = choice_map.pop((bid, q['state_id']), None)
                require(saved and saved['state'] == q['state'] and saved['decision'] == q['decision'] and
                        saved['configuration_id'] == cell['configuration_id'] and not saved['fixture_only'], 'Changed pre-outcome choice')
                decision = q['decision']; require(decision['budget'] == budgets[i], 'Saved action did not reproduce')
                expected = json.loads(json.dumps(None if predictions is None else predictions[i]))
                max_difference = max(max_difference, max_numeric_difference(expected, decision['predictions']),
                                     max_numeric_difference(resources, decision['predicted_resources']))
                require(max_difference <= 1e-7, 'Prediction reproduction exceeded tolerance')
                if uses:
                    require(decision['feature_vector_sha256'] == hashlib.sha256(embeddings[i].tobytes()).hexdigest(), 'Changed causal feature bytes')
                expected_requests.extend(ledger(q, budgets[i])); actions.append(q['action_record']); items.append({'state': q['state']})
            elapsed = (utc(batch['completed_at_utc']) - utc(batch['admitted_at_utc'])).total_seconds()
            require(abs(elapsed - batch['wall_seconds']) < .1 and batch['wall_seconds'] + 1e-6 >= max(q['latency_seconds'] for q in queries), 'Inconsistent physical clocks')
            require(min(q['latency_seconds'] for q in queries) + 1e-6 >= batch['prefix_stage_wall_seconds'] + feature['wall_seconds'] + batch['controller_stage_wall_seconds'], 'Full shared work excluded')
            max_delay = max(max_delay, trace_check(batch, expected_requests)); all_batches.append(batch)
        require(not choice_map and (not uses or sorted(seen_features) == list(range(len(ids)))), 'Unmatched choices/features')
        total += len(choices)
    require(manifest['counts'] == {'queries': total, 'batches': len(all_batches), 'errors': 0}, 'Manifest counts differ')
    shuffled = configurations(); random.Random(42).shuffle(shuffled)
    expected_order = []
    for block in range(len(ids)//8):
        rotation = 7*block % len(shuffled)
        for cell in shuffled[rotation:] + shuffled[:rotation]:
            for offset in range(0,8,cell['batch_size']):
                expected_order.append(f'block{block}:{cell["name"]}:{offset}')
    require([b['batch_id'] for b in sorted(all_batches,key=lambda b:utc(b['admitted_at_utc']))] == expected_order,
            'Counterbalanced execution order changed')
    grades = check_grades(items, actions, official, 'numeric_v2')
    require(manifest['run_config']['sampling'] == models['refit']['sampling'], 'Sampling changed')
    return all_batches, {'questions': len(ids), 'configurations': len(cells), 'queries': total, 'grades_reproduced': grades,
        'maximum_prediction_difference': max_difference, 'maximum_finish_to_resolve_seconds': max_delay,
        'manifest_sha256': digest(directory / 'manifest.json')}


def audit_training(root, models, official, registry):
    directory=root/'training'; m=json.loads((directory/'manifest.json').read_text());source_check(root,m)
    require(m['purpose']=='batch_voc_training' and m['status']=='complete' and
            m['dataset']['sha256']==registry['cohort_sha256']['train64.jsonl'] and
            m['run_config']['purpose']=='development' and m['old_feature_forward_calls']==320,
            'Changed training protocol')
    old_path=Path('artifacts/batch-voc-20261110/old-training-items.json')
    require(digest(old_path)==registry['old_training_snapshot_sha256']==m['old_training_sha256'], 'Changed old fitting-only labels')
    old=json.loads(old_path.read_text())['items'];new=json.loads((directory/'new-training-items.json').read_text())
    require(len(old)==320 and len(new)==64 and len({r['question_key'] for r in old+new})==384,
            'Training question membership changed')
    model=models['refit'];require(model['training_questions']==[r['question_key'] for r in old+new], 'Model question list changed')
    for name,count in (('old-features.npy',320),('new-features.npy',64)):
        a=np.load(directory/name,allow_pickle=False)
        require(a.shape==(count,1024) and a.dtype==np.float32 and np.isfinite(a).all(), 'Invalid training feature matrix')
    prefixes=read_jsonl(directory/'prefix-states.jsonl');require(len(prefixes)==64,'Missing training prefixes')
    require([p['state'] for p in prefixes]==[r['state'] for r in new] and
            all(p['prefix_sha256']==prefix_hash(State.from_dict(p['state'])) for p in prefixes), 'Paired training prefixes changed')
    batches=read_jsonl(directory/'resource-batches.jsonl');require(len(batches)==176,'Missing resource training contexts')
    seen=set();uniform={};items=[];actions=[]
    for batch in batches:
        block=batch['block_index'];kind=batch['kind'];target=batch['target_budget'];repeat=batch['repeat']
        key=(block,kind,target,repeat);require(key not in seen,'Duplicate context');seen.add(key)
        require(0<=block<8 and len(batch['queries'])==8, 'Invalid training block')
        require((kind=='uniform' and target in (0,128,512,1536) and 0<=repeat<4) or
                (kind in ('round_robin','half_stop_long','half_mid_long') and target is None and 0<=repeat<2),
                'Unregistered training context')
        states=[State.from_dict(q['state']) for q in batch['queries']]
        require(json.loads(json.dumps([s.to_dict() for s in states]))==[r['state'] for r in new[8*block:8*(block+1)]], 'Counterfactual training prefix drift')
        require(batch['feature_stage']['gpu_forward_calls']==8 and batch['feature_stage']['prefix_sha256']==[prefix_hash(s) for s in states],
                'Unrecorded training feature work')
        requested=([target]*8 if kind=='uniform' else
            [(0,128,512,1536)[i%4] for i in range(8)] if kind=='round_robin' else
            [0 if i<4 else 1536 for i in range(8)] if kind=='half_stop_long' else
            [512 if i<4 else 1536 for i in range(8)])
        for i,(q,s,cap) in enumerate(zip(batch['queries'],states,requested)):
            budget=cap if s.finish_reason=='length' else 0
            require(q['decision']['budget']==budget and q['repeat']==repeat,'Changed training budget/seed')
            ledger(q,budget,repeat,deployment=False);actions.append(q['action_record']);items.append({'state':q['state']})
            if kind=='uniform' and (target==0 or s.finish_reason=='length'):
                uniform.setdefault((8*block+i,str(target)),[]).append(q['action_record'])
        total=batch['prefix_wall_seconds']+batch['feature_stage']['wall_seconds']+batch['action_wall_seconds']
        latency=batch['prefix_wall_seconds']+batch['feature_stage']['wall_seconds']+np.mean([q['latency_seconds'] for q in batch['queries']])
        require(abs(total-batch['equivalent_full_batch_seconds'])<1e-7 and
                abs(latency-batch['equivalent_full_mean_latency_seconds'])<1e-7 and
                batch['cost_role']=='Training-only counterfactual-equivalent work, not additional measured deployment points',
                'Training-equivalent and actual deployment cost confused')
    for i,row in enumerate(new):
        for budget,label in row['observed'].items():
            outcomes=uniform.pop((i,budget),None);require(outcomes and len(outcomes)==4,'Missing uniform-only training labels')
            expected=[np.mean([r['correct'] for r in outcomes]),np.mean([r['cost']['generated_tokens'] for r in outcomes])/1024]
            require(np.max(np.abs(np.asarray(label)-expected))<1e-12,'Training labels changed or mixed-context labels duplicated')
    require(not uniform and m['counts']=={'queries':1408,'batches':176,'errors':0},'Training totals changed')
    report=json.loads((root/'model/TRAINING_REPORT.json').read_text())
    for source,sha in report['input_sha256'].items():
        path=old_path if Path(source).name=='old-training-items.json' else directory/Path(source).name
        require(digest(path)==sha,'Frozen fit input changed')
    held=[q for fold in report['nested_outer_folds'] for q in fold['held_question_keys']]
    require(len(held)==64 and set(held)=={r['question_key'] for r in new} and
            report['prior_B_C_E_test_labels_used_for_fitting'] is False,'Nested validation membership changed')
    require(report['selected']==min(report['selection_grid'],key=lambda r:(r['question_mean_probability_mse'],-r['ridge_alpha'],r['feature_family']=='semantic')),
            'Training-only model selection changed')
    grades=check_grades(items,actions,official,'numeric_v2')
    return {'questions':384,'new_questions':64,'accuracy_label_repeats':4,'resource_batches':176,'grades_reproduced':grades,
        'unique_frozen_feature_forwards':384,'training_context_equivalent_costs_not_summed_as_session_cost':True,
        'fitted_input_hashes_match':True,'nested_outer_questions_verified':64,'manifest_sha256':digest(directory/'manifest.json')}


def audit_resumption(root,price):
    path=root/'FROZEN_RESUME.json'
    if not path.exists():return None
    from scripts.resume_frozen_batch_study import check_budget,FROZEN_FILES,ORCHESTRATION_FILES
    row=json.loads(path.read_text());plan=row['plan'];old=row['initial_workflow_verbatim']
    previous=json.loads(old['completed.json']);lock=json.loads(old['TEST_SIZE_LOCK.json'])
    require(previous['status']=='training_only_no_test_allowance' and previous['questions_per_configuration']==0
        and old['exit_code.txt'].strip()=='0' and lock['questions']==0 and
        lock==json.loads(json.dumps(test_size(lock['timing16_wall_seconds'],lock['remaining_seconds']))),
        'Invalid pre-resumption closure')
    require(row['new_heldout_outcomes_read'] is False and row['decision']==json.loads((root/'TEST_SIZE_LOCK.json').read_text())
        and previous['controller_sha256']==row['controller_sha256']==digest(root/'model/controller.json'),
        'Resume altered model, decisions, or blinding')
    freeze=json.loads((root/'MODEL_FREEZE.json').read_text())
    start=json.loads((root/'test-phase.json').read_text())['started_at_utc']
    require(utc(freeze['frozen_at_utc'])<utc(previous['finished_at_utc'])<utc(row['started_at_utc'])<=utc(start),
        'Resume was not sealed after closure and before held-out generation')
    commit=(root.parent/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(plan['frozen_generator_commit']==commit and set(FROZEN_FILES)<=plan['frozen_file_sha256'].keys()
        and set(ORCHESTRATION_FILES)<=plan['orchestration_file_sha256'].keys(),'Incomplete frozen/resume source proof')
    for revision,files in ((commit,plan['frozen_file_sha256']),(plan['orchestration_commit'],plan['orchestration_file_sha256'])):
        for name,sha in files.items():
            payload=subprocess.check_output(['git','show',revision+':'+name])
            require(hashlib.sha256(payload).hexdigest()==sha,'Resumed source differs from Git')
    require(row['source_sha256']==plan['orchestration_file_sha256']['scripts/resume_frozen_batch_study.py']
        and plan['verified_full_machine_usd_per_hour']==price['gpu_cpu_memory_usd_per_hour'],
        'Resume helper or resource price differs')
    transport=subprocess.check_output(['git','show',plan['orchestration_commit']+':'+plan['transport_source_path']])
    require(hashlib.sha256(transport).hexdigest()==plan['transport_source_sha256'],'Resume transport differs from Git')
    from scripts.global_gpu_profiles import verify as verify_global
    raw=subprocess.check_output(['git','show',plan['orchestration_commit']+':'+plan['price_snapshot_path']])
    require(hashlib.sha256(raw).hexdigest()==plan['price_snapshot_sha256'],'Resume price bytes differ from Git')
    snapshot=json.loads(raw);fresh=verify_global(snapshot,price['region'],price['machine_type'],price['gpu_type'],price['zone'])
    require(all(fresh[k]==price[k] for k in ('gpu_usd_per_hour','gpu_cpu_memory_usd_per_hour')) and
        0<=plan['provider_start_epoch']-utc(snapshot['retrieved_at_utc']).timestamp()<=7200,'Resume price is stale or changed')
    check_budget(json.loads((root/'study-plan.json').read_text()),plan,row['decision']['remaining_seconds'])
    finished=utc(json.loads((root/'test/manifest.json').read_text())['finished_at_utc']).timestamp()
    require(finished<=plan['provider_deadline_epoch']-600,'Resumed test exceeded protected deadline')
    return {'status':'passed','seal_sha256':digest(path),'generator_commit':commit,
        'orchestration_commit':plan['orchestration_commit'],'prior_planning_usd':plan['prior_planning_usd'],
        'original_no_test_decision_preserved':True,'controller_refitted':False,'allowance_reset':False}


def audit(root, choice_commit, official_train, price_snapshot, machine_record):
    import pyarrow.parquet as pq
    root = Path(root); registry = json.loads(Path('examples/cohorts/batch-voc-20261110/manifest.json').read_text())
    require(digest(official_train) == registry['official_train_parquet_sha256'], 'Changed official data')
    sealed = require_committed_files(seal_paths(root.parent), choice_commit)
    mode=json.loads((root/'study-plan.json').read_text())['provisioning_model']
    price = verify(json.loads(Path(price_snapshot).read_text()), json.loads(Path(machine_record).read_text()), mode)
    resumption=audit_resumption(root,price)
    completed = json.loads((root / 'completed.json').read_text()); freeze = json.loads((root / 'MODEL_FREEZE.json').read_text())
    require(completed['status'] == 'complete' and (root / 'exit_code.txt').read_text().strip() == '0', 'Incomplete guest study')
    require(freeze['controller_sha256'] == completed['controller_sha256'] == digest(root / 'model/controller.json') and
            freeze['any_heldout_generation_started'] is False, 'Controller freeze changed')
    lock = json.loads((root / 'TEST_SIZE_LOCK.json').read_text())
    # JSON object keys are strings, including the registered cohort-size keys.
    require(lock == json.loads(json.dumps(test_size(lock['timing16_wall_seconds'], lock['remaining_seconds']))) and
            lock['questions'] == completed['questions_per_configuration'], 'Held-out size rule changed')
    test_start = json.loads((root / 'test-phase.json').read_text())['started_at_utc']
    timing_end = json.loads((root / 'timing16-phase.json').read_text())
    require(timing_end['exit_code'] == 0 and utc(freeze['frozen_at_utc']) < utc(test_start), 'Pre-test freeze not established')
    models = {'original': json.loads(Path('artifacts/budget-large-20261109/run/controller.json').read_text()),
              'secondary': json.loads(Path('artifacts/full-budget-selection-20261109/controller.json').read_text()),
              'refit': json.loads((root / 'model/controller.json').read_text())}
    require(models['refit']['gpu_usd_per_hour'] == price['gpu_usd_per_hour'] and models['refit']['training_question_count'] == 384,
            'Resource price or training count changed')
    official = {'train': pq.read_table(official_train).to_pylist()}
    training_report = audit_training(root, models, official, registry)
    timing_batches, timing_report = audit_evaluation(root, 'timing16', models, official, registry)
    batches, test_report = audit_evaluation(root, 'test', models, official, registry, sealed=True)
    require(test_report['questions'] == lock['questions'], 'Different held-out sample size')
    summary = summarize_batches(batches, price['gpu_usd_per_hour'], price['cpu_memory_usd_per_hour'])
    return {'status': 'passed', 'summary': summary, 'price': price, 'test': test_report, 'timing': timing_report,'training':training_report,
        'frozen_resumption':resumption,
        'choice_seal_commit': choice_commit, 'committed_causal_files_sha256': sealed, 'source_sha256': digest(__file__),
        'raw_files_rewritten': False, 'test_size_selected_from_training_runtime_only': True,
        'primary_configuration': MODEL + '::BatchVoC_cost_0.1_latency_0.05_batch_8',
        'primary_baseline': MODEL + '::Fixed_512_batch_8',
        'scope': 'Fresh question-held-out confirmation of the registered controller suite; same frozen 0.6B solver, one measured serving repeat. Dense frontier/fit comparisons are exploratory.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'choice-commit', 'official-train', 'price-snapshot', 'machine-record', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.choice_commit, args.official_train, args.price_snapshot, args.machine_record)
    with Path(args.output).open('x') as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'test': report['test']}))


if __name__ == '__main__':
    main()
